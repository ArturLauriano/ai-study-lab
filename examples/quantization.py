"""Quantização didática de pesos. Python 3.10+, sem dependências."""
from math import ceil, isfinite

X4 = [-2, -0.75, 0.375, 1.25, 4, 0.5, -0.875, 2]
X3 = [-2, -0.75, 0.68, 4]
CODEBOOK = [-1, -0.5, -0.2, -0.05, 0, 0.15, 0.4, 1]

def validate(xs, bits):
    if not xs or not all(isfinite(x) for x in xs):
        raise ValueError("Use um vetor não vazio de números finitos.")
    if not isinstance(bits, int) or bits < 2:
        raise ValueError("bits deve ser inteiro >= 2.")

def clip(y, low, high):
    return min(max(y, low), high)

def affine(xs, bits=4):
    """Uniforme assimétrica: códigos inteiros sem sinal."""
    validate(xs, bits)
    qmin, qmax = 0, 2**bits - 1
    xmin, xmax = min(min(xs), 0), max(max(xs), 0)
    s = (xmax - xmin) / (qmax - qmin) or 1.0
    z = clip(round(qmin - xmin/s), qmin, qmax)
    q = [clip(round(x/s) + z, qmin, qmax) for x in xs]
    return s, z, q, [s*(c-z) for c in q]

def symmetric(xs, bits=4):
    """Uniforme simétrica: [-7,+7] para 4 bits; código -8 não utilizado."""
    validate(xs, bits)
    qmax = 2**(bits-1)-1
    s = max(map(abs, xs)) / qmax or 1.0
    q = [clip(round(x/s), -qmax, qmax) for x in xs]
    return s, 0, q, [s*c for c in q]

def nonuniform(xs, codebook=CODEBOOK):
    """Índice de nível normalizado; codebook didático, não NF4 real."""
    validate(xs, 3)
    if len(codebook) != 8 or not all(isfinite(v) and -1 <= v <= 1 for v in codebook):
        raise ValueError("O codebook de 3 bits deve conter 8 níveis finitos em [-1,1].")
    a = max(map(abs, xs)) or 1.0
    u = [x/a for x in xs]
    d = [[abs(v-c) for c in codebook] for v in u]
    q = [min(range(8), key=row.__getitem__) for row in d]
    return a, u, d, q, [a*codebook[c] for c in q]

def storage_bytes(n, bits=4, group_size=8, metadata_bytes_per_group=3):
    """Tamanho teórico; códigos empacotados globalmente, sem padding."""
    if n < 1 or bits < 1 or group_size < 1 or metadata_bytes_per_group < 0:
        raise ValueError("Tamanho, bits e grupos devem ser positivos.")
    payload = ceil(n*bits/8)
    metadata = ceil(n/group_size)*metadata_bytes_per_group
    return {"fp16": 2*n, "payload": payload, "metadata": metadata,
            "total": payload+metadata}

def table(xs, q, reconstructed):
    print(" i  x original    código    x reconstruído  erro (x̂ - x)")
    for i,(x,c,h) in enumerate(zip(xs,q,reconstructed),1):
        print(f"{i:2d} {x:11.6f} {c:8d} {h:16.6f} {h-x:+14.6f}")
    print(f"Erro absoluto médio: {sum(abs(h-x) for x,h in zip(xs,reconstructed))/len(xs):.6f}")

def compare_same_vector(xs=X4):
    """Compare os três métodos no mesmo conjunto de pesos."""
    _,_,qa,ha=affine(xs)
    _,_,qs,hs=symmetric(xs)
    _,_,_,qn,hn=nonuniform(xs)
    print("\nComparação no mesmo vetor: UINT4, INT4 e codebook de 3 bits")
    print(" i      x         q_afim    x̂_afim    q_sim    x̂_sim  q_code    x̂_code")
    for i,(x,a,ah,b,bh,c,ch) in enumerate(zip(xs,qa,ha,qs,hs,qn,hn),1):
        print(f"{i:2} {x:9.4f} {a:11d} {ah:10.4f} {b:8d} {bh:10.4f} {c:7d} {ch:10.4f}")
    for label,h in (("UINT4",ha),("INT4",hs),("codebook 3 bits",hn)):
        print(f"{label}: MAE={sum(abs(x-z) for x,z in zip(xs,h))/len(xs):.6f}")

def main():
    s,z,q,h = affine(X4)
    print("1. Assimétrica UINT4 | qmin=0, qmax=15")
    print(f"s=(4-(-2))/(15-0)={s:g}; z=clip(round(0-(-2)/s),0,15)={z}")
    print("q=clip(round(x/s)+z,0,15); x̂=s*(q-z)")
    table(X4,q,h)
    s,z,q,h=symmetric(X4)
    print(f"\n2. Simétrica INT4 | s=max(|x|)/7={s:.6f}; z={z}")
    print("q=clip(round(x/s),-7,7); x̂=s*q")
    table(X4,q,h)
    a,u,d,q,h=nonuniform(X3)
    print(f"\n3. Não uniforme 3 bits | A={a}; codebook={CODEBOOK}")
    print(f"u=x/A: {u}; d[i,j]=|u[i]-codebook[j]|")
    print("Colunas j:       " + " ".join(f"{j:>7}" for j in range(8)))
    for i,row in enumerate(d):
        print(f"C{i+1}: " + " ".join(f"{v:7.4f}" for v in row) + f" -> j={q[i]}")
    print("q=argmin_j d[i,j]; x̂=A*codebook[q]")
    table(X3,q,h)
    compare_same_vector()
    print("\n4. Memória teórica WQ (512×64):")
    for g in (8,64):
        m=storage_bytes(512*64,group_size=g)
        print(f"grupo {g}: " + ", ".join(f"{k}={v/1024:g} KiB" for k,v in m.items()))
    print("Os códigos Python ainda não estão empacotados em nibbles.")
    print("\n5. Aplicação a uma projeção linear sintética y = W @ x")
    a=[1, 0.5, -0.25, 2]
    for i,w in enumerate([X4[:4],X4[4:]]):
        _,_,_,wh=affine(w)
        original=sum(v*t for v,t in zip(w,a))
        approx=sum(v*t for v,t in zip(wh,a))
        print(f"saída {i+1}: {original:.6f} -> {approx:.6f} (erro {approx-original:+.6f})")

if __name__ == "__main__":
    main()

