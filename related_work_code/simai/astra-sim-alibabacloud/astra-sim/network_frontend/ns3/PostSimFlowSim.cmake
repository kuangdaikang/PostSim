# Compile the vendored upstream flow engine, not a header-only reimplementation.
set(postsim_flow_core "${CMAKE_CURRENT_LIST_DIR}/../flowsim")
target_sources(scratch_AstraSimNetwork PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/FlowSim.cc"
  "${postsim_flow_core}/Topology.cc"
  "${postsim_flow_core}/Chunk.cc"
  "${postsim_flow_core}/Device.cc"
  "${postsim_flow_core}/EventQueue.cc")
