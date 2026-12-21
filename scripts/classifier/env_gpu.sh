# À sourcer depuis la racine du dépôt, sur la machine Linux qui porte le GPU :
#   . scripts/classifier/env_gpu.sh
#
# Tout ce que l'entraînement télécharge (uv, paquets, poids pré-entraînés, réglages d'Ultralytics) reste dans
# le dépôt, sous .tools/, .venv-gpu/ et .cache/ : rien n'est écrit dans le dossier personnel, et supprimer ces
# trois dossiers remet la machine dans son état d'origine.

_racine="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"

export UV_CACHE_DIR="$_racine/.cache/uv"
export XDG_CACHE_HOME="$_racine/.cache"
export HF_HOME="$_racine/.cache/huggingface"
export TORCH_HOME="$_racine/.cache/torch"
export YOLO_CONFIG_DIR="$_racine/.cache/ultralytics"
# Ultralytics installe sinon de lui-même les paquets qui lui manquent
export YOLO_AUTOINSTALL=false
export PYTHONDONTWRITEBYTECODE=1
export PATH="$_racine/.venv-gpu/bin:$_racine/.tools/uv:$PATH"

unset _racine
