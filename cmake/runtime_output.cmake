set(BASALT_RUNTIME_OUTPUT_DIR "" CACHE PATH
    "Absolute directory for shipped executables (empty uses the source bin directory)")

function(_basalt_runtime_output_dir out)
  if(BASALT_RUNTIME_OUTPUT_DIR STREQUAL "")
    get_filename_component(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(dir "${root}/bin")
  elseif(IS_ABSOLUTE "${BASALT_RUNTIME_OUTPUT_DIR}")
    set(dir "${BASALT_RUNTIME_OUTPUT_DIR}")
  else()
    message(FATAL_ERROR "BASALT_RUNTIME_OUTPUT_DIR must be an absolute path")
  endif()
  set(${out} "${dir}" PARENT_SCOPE)
endfunction()

function(basalt_ship_to_bin target)
  _basalt_runtime_output_dir(dir)
  # A generator expression suppresses the per-configuration subdirectory.
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${dir}>")
endfunction()
