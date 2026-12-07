#!/bin/sh
# Copies every shared library that torch links from /opt into /usr/lib/x86_64-linux-gnu. Run at image build time
# (env/drover.def, %post) and safe to rerun.
#
# Why: on some HPC systems, Apptainer mounts the host's /opt over the container's /opt at run time, which hides the NGC
# image's /opt/hpcx. torch links HPC-X's OpenMPI (libmpi.so.40 and what it pulls in), so `import torch` then fails
# with "libmpi.so.40: cannot open shared object file". /usr/lib/x86_64-linux-gnu is one of glibc's default search
# directories: when the linker cache points at /opt and that file is hidden, the loader falls back to it. The
# copies are the same files, so nothing changes where /opt is visible (as during the build).
#
# Usage: copy_opt_libs.sh [destination]    prints one line per library copied
set -eu
DEST=${1:-/usr/lib/x86_64-linux-gnu}
mkdir -p "$DEST"
TORCH=$(python -c "import importlib.util as u, os; print(os.path.dirname(u.find_spec('torch').origin))")

# ldd lists the whole transitive closure; keep what resolves under /opt ("soname => /opt/... (0x...)")
for f in "$TORCH"/lib/*.so* "$TORCH"/_C*.so; do
    [ -f "$f" ] && ldd "$f" 2>/dev/null
done | awk '$2 == "=>" && $3 ~ /^\/opt\// {print $1, $3}' | sort -u > /tmp/opt_libs.txt

n=0
while read -r soname path; do
    if [ -e "$DEST/$soname" ]; then
        echo "kept   $DEST/$soname (already there; torch resolves $path)"
        continue
    fi
    cp -L "$path" "$DEST/$soname"
    echo "copied $path -> $DEST/$soname"
    n=$((n + 1))
done < /tmp/opt_libs.txt
rm -f /tmp/opt_libs.txt
echo "$n libraries copied out of /opt"
