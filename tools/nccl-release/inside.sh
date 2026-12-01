#!/bin/bash
# Runs inside the build container (build.sh starts it): builds NCCL from /in/src.tar into /work and packages the
# library into /out/<name>/ and /out/<name>.tar.xz. Settings come from build.sh in the environment.
set -euo pipefail
: "${JOBS:?}" "${GENCODE:?}" "${COMMIT:?}" "${COMMIT_FULL:?}" "${BRANCH:?}" "${BASE:?}" "${CARDS:?}" "${DRIVER:?}"
t0=$(date +%s)
rm -rf /work/src /work/build
mkdir -p /work/src
tar xf /in/src.tar -C /work/src
cd /work/src

VERSION=$(awk '$1=="NCCL_MAJOR"{a=$3} $1=="NCCL_MINOR"{b=$3} $1=="NCCL_PATCH"{c=$3} END{print a"."b"."c}' makefiles/version.mk)
CUDA=$(nvcc --version | sed -n 's/.*release \([0-9.]*\), V\([0-9.]*\).*/\2/p')   # 12.9.86
CUDA_MM=$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')              # 12.9
ARCH=$(uname -m)
NAME=nccl-vramshare-$VERSION-$COMMIT-cuda$CUDA_MM-$ARCH
echo "== $NAME: make -j$JOBS src.build, NVCC_GENCODE=$GENCODE"

# No .git in the archive: the commit goes in by hand (NCCL_DEBUG=INFO prints it)
export CXXFLAGS="-DNCCL_GIT_COMMIT_HASH=\\\"$COMMIT\\\" -DNCCL_GIT_BRANCH=\\\"$BRANCH\\\""
make -j"$JOBS" src.build BUILDDIR=/work/build NVCC_GENCODE="$GENCODE"
t1=$(date +%s)
echo "== built in $((t1 - t0)) s"

P=/out/$NAME
rm -rf "$P" "$P.tar.xz"
mkdir -p "$P/lib"
cp -a /work/build/lib/libnccl.so* "$P/lib/"
cp -a /work/build/include "$P/include"
lib=$P/lib/libnccl.so.$VERSION
size_g=$(stat -c %s "$lib")
strip --strip-debug "$lib"          # host debug info only (-g); symbols and the GPU code stay
cp LICENSE.txt ThirdPartyNotices.txt "$P/"

sass=$(cuobjdump --list-elf "$lib" | grep -o 'sm_[0-9]*[a-z]*' | sort -u -V | tr '\n' ' ')
ptx=$(cuobjdump --list-ptx "$lib" | grep -o 'sm_[0-9]*[a-z]*' | sort -u -V | sed 's/sm_/compute_/' | tr '\n' ' ')
glibc=$(objdump -T "$lib" | grep -o 'GLIBC_[0-9.]*' | sort -u -V | tail -1)
glibcxx=$(objdump -T "$lib" | grep -o 'GLIBCXX_[0-9.]*' | sort -u -V | tail -1)
needed=$(readelf -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')

cat > "$P/BUILDINFO" <<EOF
name:          $NAME
source:        https://github.com/Cinderella-Man/nccl-vramshare commit $COMMIT_FULL ($BRANCH)
NCCL:          $VERSION
built:         $(date -u +%FT%TZ), $((t1 - t0)) s, make -j$JOBS src.build
build image:   $BASE + libvulkan-dev $(dpkg-query -W -f '${Version}' libvulkan-dev) (Dockerfile in VRAMShare tools/nccl-release)
system:        $(. /etc/os-release; echo "$PRETTY_NAME"), $(ldd --version | head -1)
nvcc:          $(nvcc --version | tail -2 | tr '\n' ' ')
host compiler: $(g++ --version | head -1)
NVCC_GENCODE:  $GENCODE
GPU code:      SASS $sass; PTX $ptx
needs:         $glibc, $glibcxx; libraries: $needed
library:       $size_g bytes as built, $(stat -c %s "$lib") after strip --strip-debug (host debug info)
EOF

CUDA_MM=$CUDA_MM VERSION=$VERSION CUDA=$CUDA ARCH=$ARCH NAME=$NAME python3 - "$P/README.md" <<'EOF'
import os, re, sys
text = open('/in/tools/README.in').read()
text = re.sub(r'@([A-Z_]+)@', lambda m: os.environ[m.group(1)], text)
open(sys.argv[1], 'w').write(text)
EOF

(cd "$P" && find . -type f ! -name SHA256SUMS | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS)
tar -C /out -cf - "$NAME" | xz -T0 -6 > "$P.tar.xz"
echo "== packaged in $(( $(date +%s) - t1 )) s"
cat "$P/BUILDINFO"
ls -l "$P.tar.xz"
