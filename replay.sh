set -eu
: "${CHECK_DIR:?Set CHECK_DIR to the official tests directory}"
PYTHON=${PYTHON:-python3}
mkdir -p scratch
clang++ -std=c++17 -Wall -Wextra -Werror -O3 -pthread -ffast-math -shared field.cpp -o scratch/field.so
unset EXTRAPOLATE
WORKERS=1 "$PYTHON" -B explore.py 67
export EXTRAPOLATE=1
WORKERS=2 "$PYTHON" -B optimize.py speed scratch/tilt67.npy 1e-9 1100,24,28,96,512,.002,700 35,32,36,128,1024,.0001,2000000
WORKERS=2 "$PYTHON" -B optimize.py deep scratch/speed.npy 1e-9 3400,24,28,96,512,.002,700 40,32,36,128,1024,.0001,2000000
WORKERS=1 "$PYTHON" -B optimize.py last scratch/deep.npy 1e-9 1600,28,28,112,512,.002,1000 50,32,36,128,1024,.0001,2000000
unset EXTRAPOLATE
WORKERS=6 "$PYTHON" -B polish.py scratch/last.npy
