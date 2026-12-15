from pathlib import Path
from src.prediction import LABELS, MONTHS

ASSETS = Path(__file__).resolve().parents[1] / "assets"
STYLE = "<style>" + (ASSETS / "fonts/fonts.css").read_text(encoding="utf-8") + (ASSETS / "trace.css").read_text(encoding="utf-8") + "</style>"


def num(x, digits=0):
    return f"{x:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def summary(score, limit, bills, paid, status):
    return f"""<div class="box score"><div class="row"><div class="tt">Temerrüt skoru</div>
<div class="sub">Gelecek ay · Random Forest</div></div>
<div class="ring"><div class="core"><small>%</small>{num(score*100)}</div>
<div>%50 eşiğinin {'üstünde' if score>.5 else 'altında' if score<.5 else 'üzerinde (eşit)'}</div></div>
<div class="stats sub"><div>Limit kullanımı<strong>%{num(100*bills[-1]/limit,1)}</strong></div>
<div>Ort. ödeme<strong>{num(sum(paid)/6)} NT$</strong></div><div>Gecikme<strong>{sum(s>0 for s in status)} / 6 ay</strong></div></div></div>"""


def history(bills, paid):
    low, high = min(0,*bills), max(1,*bills,*paid)
    def y(v):
        return 137-105*(v-low)/(high-low)
    bars = ""
    for i,(b,p) in enumerate(zip(bills, paid)):
        x = 43+i*86
        for left,v,c in [(x-20,b,"var(--blue)"),(x+2,p,"var(--green)")]:
            bars += f'<rect x="{left}" y="{min(y(v),y(0))}" width="18" height="{abs(y(v)-y(0))}" rx="1" fill="{c}"><title>{num(v)} NT$</title></rect>'
        bars += f'<text x="{x}" y="{min(y(b),y(p),y(0))-7}">{num(b/1000,1)}k</text><text x="{x}" y="162">{MONTHS[i][:3]}</text>'
    return f"""<div class="box history"><div class="row"><div class="tt">Altı aylık hareketler</div>
<div class="sub"><span style="color:var(--blue)">● Ekstre</span>　<span class="teal">● Ödeme</span>　NT$</div></div>
<svg viewBox="0 0 516 174" width="100%" role="img" aria-label="Altı aylık ekstre ve ödeme grafiği" fill="var(--soft)" font-size="15" text-anchor="middle">
<path d="M0 69H516 M0 {y(0)}H516" stroke="var(--line)"/>{bars}</svg></div>"""


def waterfall(base, ranked, score):
    steps = [(LABELS.get(k,k),v) for k,v in ranked[:5]] + [("Diğer katkılar",sum(v for _,v in ranked[5:]))]
    levels = [base]
    for _,v in steps:
        levels.append(levels[-1]+v)
    low, span = min(levels), max(max(levels)-min(levels),.001)
    html = '<div class="box trace"><div class="row"><div class="tt">Tahminin oluşumu</div><div class="sub">SHAP · yüzde puan</div></div>'
    html += f'<div class="bound"><span>Referans</span><span></span><strong>%{num(base*100,2)}</strong></div>'
    for (name,v),a,b in zip(steps, levels,levels[1:]):
        color = "var(--orange)" if v>0 else "var(--green)"
        html += f'<div class="step"><span>{name}</span><div class="track" style="--tone:{color};--end:{100*(b-low)/span}%"><b style="left:{100*(min(a,b)-low)/span}%;width:{100*abs(v)/span}%"></b></div><span style="color:{color}">{v*100:+.2f}</span></div>'
    html += f'<div class="bound"><span>Model skoru</span><span></span><strong>%{num(score*100,2)}</strong></div>'
    return html + '<div class="sub legend"><span class="amber">+ Artıran</span><span class="teal">− Azaltan</span>Her çubuk öncekinin bittiği yerden başlar.</div></div>'
