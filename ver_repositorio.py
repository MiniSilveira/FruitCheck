import os
import subprocess
from collections import defaultdict
from pathlib import Path

MB = 1024 * 1024
LIMITE_GRANDE_MB = 20


def git(*args, entrada=None):
    r = subprocess.run(
        ["git", *args], capture_output=True, text=True,
        input=entrada, encoding="utf-8", errors="replace",
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} falhou: {r.stderr.strip()}")
    return r.stdout


def arvore(ref):
    saida = git("ls-tree", "-r", "-l", "-z", ref)
    ficheiros = []
    for entrada in saida.split("\0"):
        if not entrada or "\t" not in entrada:
            continue
        meta, caminho = entrada.split("\t", 1)
        tamanho = meta.split()[3]
        ficheiros.append((caminho, 0 if tamanho == "-" else int(tamanho)))
    return ficheiros


def resumo_arvore(titulo, ref):
    try:
        ficheiros = arvore(ref)
    except RuntimeError as erro:
        print(f"\n== {titulo} ==\nNao foi possivel ler {ref}: {erro}")
        return
    total = sum(t for _, t in ficheiros)
    por_pasta = defaultdict(lambda: [0, 0])
    for caminho, tamanho in ficheiros:
        pasta = caminho.split("/", 1)[0] if "/" in caminho else "(raiz)"
        por_pasta[pasta][0] += 1
        por_pasta[pasta][1] += tamanho
    print(f"\n== {titulo} ({ref}) ==")
    print(f"{len(ficheiros)} ficheiros, {total / MB:.1f} MB (sem compressao)")
    for pasta, (n, t) in sorted(por_pasta.items(), key=lambda x: -x[1][1])[:8]:
        print(f"  {pasta}: {n} ficheiros, {t / MB:.1f} MB")
    grandes = sorted((f for f in ficheiros if f[1] >= LIMITE_GRANDE_MB * MB), key=lambda x: -x[1])
    print(f"Ficheiros com {LIMITE_GRANDE_MB} MB ou mais: {len(grandes)}")
    for caminho, tamanho in grandes[:10]:
        print(f"  {tamanho / MB:.1f} MB  {caminho}")


def a_enviar():
    print("\n== O que um push enviaria (origin/main..HEAD) ==")
    try:
        commits = git("log", "--oneline", "origin/main..HEAD").strip().splitlines()
        print(f"{len(commits)} commits por enviar:")
        for linha in commits:
            print("  ", linha)
        objetos = git("rev-list", "--objects", "origin/main..HEAD")
        info = git("cat-file", "--batch-check=%(objecttype) %(objectsize) %(rest)", entrada=objetos)
    except RuntimeError as erro:
        print("Nao foi possivel calcular:", erro)
        return
    blobs = []
    for linha in info.splitlines():
        partes = linha.split(" ", 2)
        if partes[0] == "blob":
            blobs.append((int(partes[1]), partes[2] if len(partes) > 2 else ""))
    total = sum(t for t, _ in blobs)
    print(f"{len(blobs)} ficheiros novos nesses commits, {total / MB:.1f} MB (sem compressao)")
    for tamanho, caminho in sorted(blobs, reverse=True)[:10]:
        print(f"  {tamanho / MB:.1f} MB  {caminho}")


def por_adicionar():
    print("\n== Ficheiros novos que um 'git add .' incluiria (nao ignorados) ==")
    saida = git("ls-files", "--others", "--exclude-standard", "-z")
    ficheiros = []
    for caminho in saida.split("\0"):
        if caminho and os.path.isfile(caminho):
            ficheiros.append((os.path.getsize(caminho), caminho))
    total = sum(t for t, _ in ficheiros)
    print(f"{len(ficheiros)} ficheiros, {total / MB:.1f} MB")
    for tamanho, caminho in sorted(ficheiros, reverse=True)[:12]:
        print(f"  {tamanho / MB:.1f} MB  {caminho}")


def main():
    if not Path(".git").exists():
        raise SystemExit("Corre este script na raiz do repositorio (onde existe a pasta .git).")
    print("Ramo:", git("rev-parse", "--abbrev-ref", "HEAD").strip())
    print("Remoto:", git("remote", "-v").strip().replace("\n", " | "))
    resumo_arvore("Ficheiros versionados localmente", "HEAD")
    resumo_arvore("Ficheiros que o GitHub ja tem", "origin/main")
    a_enviar()
    por_adicionar()
    gi = Path(".gitignore")
    print("\n== .gitignore ==")
    print(gi.read_text(encoding="utf-8") if gi.exists() else "(nao existe)")


if __name__ == "__main__":
    main()
