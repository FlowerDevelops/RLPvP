#ifndef PVPRL_BRIDGE_H
#define PVPRL_BRIDGE_H
int run_bridge(const char *checkpoint_path, const char *save_path, int do_online_train);
int run_serve(const char *checkpoint_path, const char *save_path, int port, int threads);
#endif
