# Portable training implementation

`launch.sh` reads a private `LINGBOT_PATHS_FILE`, resolves a selected config from the submission `configs/` directory, validates required external assets, copies the official source, applies V6/checkpoint/history patches, and launches the distributed trainer. Use a new run directory for every stage. The selected configs are the only formal recipe; older exploratory profiles are not included.

`Training/data/` contains only public/lightweight manifests, task lists, clean normalization metadata and the hard-stage episode manifest. No episode tensors or checkpoint data are stored here.
