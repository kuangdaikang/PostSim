"""Run the upstream entry point and close this driver's private Ray cluster."""
import runpy
import signal


def _stop(signum, frame):
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        runpy.run_module("verl.trainer.main_ppo", run_name="__main__")
    finally:
        import ray

        ray.shutdown()


if __name__ == "__main__":
    main()
