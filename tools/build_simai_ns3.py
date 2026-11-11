"""Stage the pinned native SimAI/ns-3 sources and build with limited CPU use."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New local build directory")
    args = parser.parse_args()
    repository, output = args.repository.resolve(), args.output.resolve()
    ns3 = repository / "ns-3-alibabacloud/simulation"
    if not (ns3 / "CMakeLists.txt").is_file():
        parser.error("Initialize the pinned ns-3-alibabacloud submodule first")
    output.mkdir(parents=True, exist_ok=False)
    stage = output / "source"
    shutil.copytree(ns3, stage, ignore=shutil.ignore_patterns("build", "cmake-cache", "__pycache__"))
    for name in ("qbb-net-device.cc", "rdma-hw.cc"):
        relative = Path("src/point-to-point/model") / name
        (stage / relative).unlink()
        (stage / relative).symlink_to(ns3 / relative)
    astra = repository / "astra-sim-alibabacloud/astra-sim"
    (stage / "src/applications/astra-sim").symlink_to(astra, target_is_directory=True)
    (stage / "src/applications/SimCCL").mkdir()
    (stage / "src/applications/SimCCL/mock").symlink_to(repository / "SimCCL/src/mock/v2.30", target_is_directory=True)
    frontend = astra / "network_frontend/ns3"
    for path in (frontend / "AstraSimNetwork.cc", *frontend.glob("*.h")):
        (stage / "scratch" / path.name).symlink_to(path)
    with (stage / "scratch/CMakeLists.txt").open("a") as stream:
        stream.write('\ninclude("${CMAKE_CURRENT_SOURCE_DIR}/../src/applications/astra-sim/network_frontend/ns3/PostSimFlowSim.cmake")\n')
    cmake = output / "cmake"
    configure = ["cmake", "-S", str(stage), "-B", str(cmake), "-DCMAKE_BUILD_TYPE=default",
                 "-DNS3_MTP=ON", "-DNS3_ASSERT=ON", "-DNS3_LOG=ON", "-DNS3_WARNINGS_AS_ERRORS=OFF",
                 "-DNS3_EXAMPLES=OFF", "-DNS3_TESTS=OFF", "-DNS3_ENABLED_MODULES=applications;csma;point-to-point;mtp",
                 f"-DNS3_OUTPUT_DIRECTORY={output / 'bin'}"]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    log = output / "build.log"
    with log.open("w") as stream:
        for command in (configure, ["cmake", "--build", str(cmake), "--target", "scratch_AstraSimNetwork", "--parallel", "2"]):
            result = subprocess.run(["nice", "-n", "10", *command], env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Native SimAI build failed; see {log}")
    print(output / "bin/scratch/ns3.36.1-AstraSimNetwork-default")


if __name__ == "__main__":
    main()
