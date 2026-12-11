cmake_minimum_required(VERSION 3.16)
project(pvprl_trainer C)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -Wall -Wextra -pedantic -D_POSIX_C_SOURCE=200809L")

find_package(OpenMP)
add_executable(pvprl_trainer
  src/main.c
  src/net.c
  src/ppo.c
  src/sim.c
  src/pool.c
  src/metrics.c
  src/bridge.c
  src/train_mt.c
)
target_include_directories(pvprl_trainer PRIVATE src ../shared)
find_package(Threads REQUIRED)
target_link_libraries(pvprl_trainer m Threads::Threads)
if(OpenMP_C_FOUND)
  target_link_libraries(pvprl_trainer OpenMP::OpenMP_C)
  target_compile_definitions(pvprl_trainer PRIVATE PVPRL_OMP=1)
endif()
