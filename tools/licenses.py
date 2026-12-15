# Generates THIRD_PARTY_LICENSES.txt for the Windows release: every crate linked into the app
# (normal dependencies of the fitstack package for x86_64-pc-windows-gnu) with its licence text.
# Usage (from anywhere): python3 tools/licenses.py THIRD_PARTY_LICENSES.txt
# Needs cargo and the dependencies fetched (cargo fetch). Output: UTF-8 with BOM, CRLF.
import json, subprocess, os, glob, collections, sys
d = json.loads(subprocess.check_output(
    ["cargo","metadata","--format-version","1","--filter-platform","x86_64-pc-windows-gnu"],
    cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
# only normal (non-dev/build) deps reachable from fitstack
nodes = {n['id']: n for n in d['resolve']['nodes']}
pk = {p['id']: p for p in d['packages']}
root = [p['id'] for p in d['packages'] if p['name']=='fitstack'][0]
seen=set(); st=[root]
while st:
    i=st.pop()
    if i in seen: continue
    seen.add(i)
    for dep in nodes[i]['deps']:
        if any(k['kind'] in (None,'normal') for k in dep['dep_kinds']):
            st.append(dep['pkg'])
pkgs = sorted([pk[i] for i in seen if pk[i]['name'] not in ('fitstack','fitstack_core')], key=lambda p:(p['name'],p['version']))
texts = collections.OrderedDict()  # text -> list of crates
missing=[]
# standard Apache-2.0 text, taken from any dependency that ships it
APACHE=None
for p in d['packages']:
    f=os.path.join(os.path.dirname(p['manifest_path']),'LICENSE-APACHE')
    if os.path.isfile(f):
        APACHE=open(f,encoding='utf-8',errors='replace').read().strip(); break
if APACHE is None: sys.exit("no LICENSE-APACHE found among the dependencies")
EGUI={'ecolor','eframe','egui','egui-wgpu','egui-winit','egui_glow','emath','epaint','epaint_default_fonts'}
MIT_BODY='''Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.'''
EGUI_MIT='MIT License\n\nCopyright (c) 2018-2021 Emil Ernerfeldt <emil.ernerfeldt@gmail.com>\n\n'+MIT_BODY
STD_MIT='MIT License\n\nCopyright (c) the respective crate authors (see each crate\'s repository)\n\n'+MIT_BODY
for p in pkgs:
    dirp = os.path.dirname(p['manifest_path'])
    files = sorted(f for f in os.listdir(dirp) if f.upper().startswith(('LICENSE','LICENCE','COPYING','UNLICENSE','NOTICE','COPYRIGHT')) and os.path.isfile(os.path.join(dirp,f)))
    if p.get('license_file'): files.append(p['license_file'])
    # include license dirs
    if p['name']=='epaint_default_fonts':
        files += [os.path.join('fonts',f) for f in sorted(os.listdir(os.path.join(dirp,'fonts'))) if f.endswith('.txt')]
    for sub in ('LICENSES','licenses'):
        sd=os.path.join(dirp,sub)
        if os.path.isdir(sd): files += [os.path.join(sub,f) for f in sorted(os.listdir(sd))]
    tag=f"{p['name']} {p['version']} ({p.get('license') or p.get('license_file')})"
    if not files: missing.append(p); 
    # a licence choice ("Apache-2.0 OR GPL-2.0-only"): the app is GPL-3.0-or-later, so take the
    # permissive option and leave the GPL-2.0 text out
    spdx0=p.get('license') or ''
    if ' OR ' in spdx0 and ('MIT' in spdx0 or 'Apache-2.0' in spdx0):
        files=[f for f in files if 'GPL' not in f.upper()]
    for f in dict.fromkeys(files):
        t=open(os.path.join(dirp,f),encoding='utf-8',errors='replace').read().strip()
        texts.setdefault(t,[]).append(tag)
    if not files or p['name']=='epaint_default_fonts':
        # no license file shipped: add the standard text of the licence(s) the SPDX expression names
        spdx=p.get('license') or ''
        if 'MIT' in spdx:
            texts.setdefault(EGUI_MIT if p['name'] in EGUI else STD_MIT,[]).append(tag)
        if 'Apache-2.0' in spdx:
            texts.setdefault(APACHE,[]).append(tag)
        if 'MIT' not in spdx and 'Apache-2.0' not in spdx:
            # stop: a release must not ship without this crate's licence text
            sys.exit(f"no licence text for {p['name']} ({spdx}): add it to tools/licenses.py")
print(len(pkgs),"crates;",len(texts),"unique texts; missing:",[(p['name'],p['license']) for p in missing], file=sys.stderr)
out=[]
out.append("Smart FITS Stacker — Third-party software licenses\n"+"="*60+"\n")
out.append("Smart FITS Stacker は以下のオープンソースソフトウェアを利用しています。\nThis software includes the following open-source components.\n")
out.append("■ 使用クレート一覧 / Crates used\n")
for p in pkgs: out.append(f"  {p['name']} {p['version']}  [{p.get('license') or p.get('license_file')}]  {p.get('repository') or ''}")
out.append("\n■ その他 / Others\n  mingw-w64 runtime (CRT startup code): public domain / ZPL-2.1\n  GCC runtime library (libgcc): GPL-3.0 with GCC Runtime Library Exception 3.1\n  (exe へ静的リンク。ランタイム例外により配布物のライセンスに制約はありません)\n")
out.append("\n■ ライセンス本文 / License texts\n")
for t,crs in texts.items():
    out.append("-"*60)
    out.append("Applies to: "+", ".join(crs))
    out.append("-"*60)
    out.append(t if t else "(ライセンスファイル同梱なし。上記 SPDX 表記のライセンスが適用されます。標準文面は下記の MIT / Apache-2.0 を参照)")
    out.append("")
open(sys.argv[1],"w",encoding="utf-8",newline="\r\n").write("﻿"+"\n".join(out))
