foreach(name protocol network cluster scheduler)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE prism_net)
  add_test(NAME ${name} COMMAND test_${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 60)
endforeach()

if(PRISM_ENGINE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(test_parity test_parity.cpp)
  target_link_libraries(test_parity PRIVATE prism_engine)
  add_executable(quantize quantize.cpp)
  target_link_libraries(quantize PRIVATE llama)

  # Each variant: make a tiny model, optionally quantize it, split it, test it.
  # tied: no output.weight, like the 1.5B model used in week 3.
  foreach(variant f32 f32_tied q4_k_m)
    set(dir ${CMAKE_CURRENT_BINARY_DIR}/models/${variant})
    file(MAKE_DIRECTORY ${dir})
    set(model ${dir}/f32.gguf)
    set(tied "")
    if(variant STREQUAL "f32_tied")
      set(tied --tied)
    endif()
    set(prepare COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/make_tiny_model.py ${model} ${tied})
    if(variant STREQUAL "q4_k_m")
      list(APPEND prepare COMMAND quantize ${dir}/f32.gguf ${dir}/q4.gguf)
      set(model ${dir}/q4.gguf)
    endif()
    add_custom_command(OUTPUT ${dir}/manifest.json ${prepare}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/split_gguf.py ${model} ${dir} --ranges 0-3,3-6,6-8
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/split_gguf.py ${model} ${dir}/eight --chunks 8
      DEPENDS make_tiny_model.py ${CMAKE_SOURCE_DIR}/tools/split_gguf.py quantize VERBATIM)
    add_custom_target(model_${variant} ALL DEPENDS ${dir}/manifest.json)
    add_test(NAME parity_${variant} COMMAND test_parity ${model} ${dir} 3)
    set_tests_properties(parity_${variant} PROPERTIES TIMEOUT 300)
  endforeach()

  # Real processes over TCP on this machine, on the format the real model uses.
  foreach(name end_to_end http)
    add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_${name}.py
      ${CMAKE_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m/q4.gguf ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m)
    set_tests_properties(${name} PROPERTIES TIMEOUT 600 RUN_SERIAL ON)
  endforeach()
  add_test(NAME fault_run COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/bench/fault_run.py --bin ${CMAKE_BINARY_DIR}
    --model ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m/q4.gguf --shards ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m/eight
    --prompts ${CMAKE_CURRENT_SOURCE_DIR}/tiny_prompts.jsonl --kills 5 --every 0.3 --max-tokens 100)
  set_tests_properties(fault_run PROPERTIES TIMEOUT 600 RUN_SERIAL ON)
  foreach(name recovery failover)
    add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_${name}.py
      ${CMAKE_BINARY_DIR} ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m/q4.gguf ${CMAKE_CURRENT_BINARY_DIR}/models/q4_k_m/eight)
    set_tests_properties(${name} PROPERTIES TIMEOUT 600 RUN_SERIAL ON)
  endforeach()
endif()
