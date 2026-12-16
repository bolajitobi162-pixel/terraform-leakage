#!/usr/bin/env bash
MAN="$HOME/mnt/Src/feature_dataset/manifest.json"
ROOT="$HOME/clones"
mkdir -p "$ROOT/.tmp"
# build todo: repos without a completed clone
python3 - "$MAN" "$ROOT" > /tmp/todo.txt <<'PY'
import json,os,sys
man,root=sys.argv[1],sys.argv[2]
for r in json.load(open(man)):
    d=r.replace('/','__')
    if not os.path.isdir(os.path.join(root,d)):
        print(r)
PY
TODO=$(wc -l < /tmp/todo.txt)
export ROOT
timeout 95 xargs -P 8 -I {} bash -c '
  r="$1"; d="${r//\//__}"
  [ -d "$ROOT/$d" ] && exit 0
  t="$ROOT/.tmp/${d}.$$"
  rm -rf "$t" 2>/dev/null
  if timeout 20 git clone --depth 1 --quiet "https://github.com/$r" "$t" 2>/dev/null; then
    mv "$t" "$ROOT/$d" 2>/dev/null || rm -rf "$t"
  else
    rm -rf "$t"
  fi
' _ {} < /tmp/todo.txt
DONE=$(ls -d "$ROOT"/*/ 2>/dev/null | grep -v '/.tmp/$' | wc -l)
rm -rf "$ROOT/.tmp"/* 2>/dev/null
echo "todo_at_start=$TODO  completed_clones_now=$DONE  / 802"
