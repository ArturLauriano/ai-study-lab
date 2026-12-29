"""Intuições de GPTQ, AWQ e QAT em problemas sintéticos, não implementações reais."""
from quantization import symmetric, clip

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def gptq_toy():
    # Uma linha W e duas entradas de calibração. H ~ X^T X.
    w = [.15, 1.4]
    inputs = [[2., 1.], [1., 2.]]
    s=0.5  # escala fixada para evidenciar a compensação
    q1 = s * clip(round(w[0]/s),-3,3)
    error = w[0]-q1
    h12=sum(x[0]*x[1] for x in inputs)
    h22=sum(x[1]**2 for x in inputs)
    # Minimiza erro quadrático de saída antes de quantizar o segundo peso.
    w2_compensated=w[1]+error*h12/h22
    q2=s*clip(round(w2_compensated/s),-3,3)
    return w, inputs, q1, error, h12, h22, w2_compensated, q2

def awq_toy():
    # y = sum(w_i*a_i) = sum((w_i*d_i)*(a_i/d_i)).
    # A primeira ativação é mais intensa; destacar coluna pode preservar seu peso.
    w=[.15,1.4]
    a=[20.,1.]
    original=dot(w,a)
    results=[]
    for d in ([1.,1.],[2.,1.],[4.,1.],[8.,1.]):
        wp=[x*f for x,f in zip(w,d)]
        ap=[x/f for x,f in zip(a,d)]
        s,_,q,wh=symmetric(wp,4)
        reconstructed=dot(wh,ap)
        results.append((d,wp,ap,s,q,reconstructed,abs(reconstructed-original)))
    return original,results

def qat_toy():
    # Um único peso treinável, escala fixa e um exemplo de treinamento.
    w=.24
    scale=.5
    x=2.
    target=1.
    lr=.1
    before=scale*clip(round(w/scale),-3,3)
    y=before*x
    loss=.5*(y-target)**2
    # STE: aproxima derivada de fake_quant(w) como 1 dentro da faixa.
    grad=(y-target)*x
    updated=w-lr*grad
    after=scale*clip(round(updated/scale),-3,3)
    next_loss=.5*(after*x-target)**2
    return w, before, y, loss, grad, updated, after, next_loss

if __name__ == "__main__":
    w,x,q1,e,h12,h22,w2,q2=gptq_toy()
    print("GPTQ — compensação guiada por erro de saída (toy)")
    print(f"W={w}, X={x}; peso1 quantizado={q1}; Δ=w1-ŵ1={e:.4f}")
    print(f"H12={h12}; H22={h22}; w2'=w2+Δ*H12/H22={w2:.6f}; ŵ2={q2}")
    print("AWQ — preservar contribuições relevantes via escala (toy)")
    y,rows=awq_toy()
    print(f"Saída original={y}")
    for d,wp,ap,s,q,yhat,err in rows:
        print(f"d={d}; W'={wp}; X'={ap}; s={s:.6f}; q={q}; saída={yhat:.6f}; |erro|={err:.6f}")
    print("QAT — fake quantization e aproximação STE (toy)")
    w,b,y,l,g,wu,a,la=qat_toy()
    print(f"w={w}; ŵ={b}; y={y}; loss={l}; grad≈(y-target)*x={g}; w'=w-lr*grad={wu}; ŵ'={a}; loss'={la}")

