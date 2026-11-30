import importlib.util

# without PyTorch, skip collecting microvasc/unet
# with PyTorch, this file does nothing
collect_ignore_glob = [] if importlib.util.find_spec("torch") else ["unet/*"]
