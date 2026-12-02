"""
Calculo de raizes de densidade de uma EOS explicita em pressao pelo algoritmo
de Topliss, Dimitrelis & Prausnitz, Comput. Chem. Eng. 12, 483 (1988).

Ideia do artigo: antes de procurar a raiz, CLASSIFICAR a curva P(rho) a T fixa
e isolar a raiz pedida num intervalo onde P(rho) e monotona crescente. Cada
etapa resolve uma equacao num intervalo que contem um e so um zero:

  preliminar  sinal de d2P/drho2 em rho -> 0
              > 0 : dP/drho sem minimo           -> curva tipo C -> etapa 3
              < 0 : dP/drho tem um minimo        -> etapa 1
  etapa 1     rho_infl: zero de d2P/drho2 (minimo de dP/drho, inflexao de P)
              dP/drho(rho_infl) > 0 : sem extremos -> tipo B -> etapa 3
              dP/drho(rho_infl) < 0 : max e min    -> tipo A -> etapa 2
  etapa 2     rho_ext: zero de dP/drho no ramo pedido
              vapor : maximo de P em [0, rho_infl]
              liquido: minimo de P em [rho_infl, rho_ub]
              P(rho_ext) do lado errado de Ps -> nao existe raiz para essa
              fase ("wrong root"): o algoritmo DIZ isso em vez de devolver a
              raiz da outra fase, como faz um Newton cego
  etapa 3     raiz de P = Ps num intervalo monotono

O artigo SUPOE que dP/drho tem no maximo um minimo e nenhum maximo no intervalo
de busca, e avisa que equacoes do tipo Benedict-Webb-Rubin violam isso a baixa
temperatura. Verificado nas EOS do LJS-cDFT (check_assumption):

  Johnson (MBWR)  viola para T* <= 0.8, mas os extremos extras de dP/drho
                  ficam DENTRO da regiao espinodal (dP < 0), onde nao mudam a
                  raiz: 0 discrepancias em 6000 estados contra varredura.
  Thol (2016)     viola de verdade: a T* <= 1.2, P(rho) tem DOIS lacos. Sem
                  protecao, 45 de 800 pedidos devolveram uma raiz espuria do
                  laco interno (rho* ~ 0.25) como se fosse vapor.
  PC-SAFT pura    cumpre (um minimo de dP/drho ate eta = 0.98).

Por isso ha uma guarda (argumento `guard`, que nao faz parte do artigo):
amostra dP/drho e reduz os colchetes as espinodais mais externas. Alem disso,
cada etapa VERIFICA a troca de sinal antes de iterar; se a hipotese falhar de
um jeito que impeca isolar a raiz, o resultado sai com status explicito em vez
de um numero silenciosamente errado.

Metodos numericos: as etapas 1 e 2 usam Newton salvaguardado por bissecao
(rtsafe); a etapa 3 usa o modelo quadratico de P(rho) que o artigo recomenda
(Taylor de 2a ordem com P, P', P''), tambem salvaguardado no colchete.

Convencao: tudo em unidades consistentes escolhidas pelo chamador. `derivs(r)`
devolve (P, dP/drho, d2P/drho2) e, opcionalmente, d3P/drho3 como 4o elemento.
"""
import math

__all__ = ['topliss_density', 'check_assumption', 'ToplissResult']


class ToplissResult(dict):
    """dict com atributos: rho, status, curve, phase, rho_infl, rho_ext,
    bounds, n_eval."""
    __getattr__ = dict.get


def _rtsafe(f, lo, hi, tol, maxit=100):
    """Newton salvaguardado por bissecao. f(x) -> (g, dg). Exige sinal
    oposto de g nos extremos; devolve (raiz, avaliacoes)."""
    glo, _ = f(lo)
    ghi, _ = f(hi)
    n = 2
    if glo == 0.0:
        return lo, n
    if ghi == 0.0:
        return hi, n
    if glo*ghi > 0.0:
        raise ValueError('colchete sem troca de sinal')
    # orienta: g(xl) < 0 < g(xh)
    xl, xh = (lo, hi) if glo < 0.0 else (hi, lo)
    x = 0.5*(lo+hi)
    dxold = abs(hi-lo)
    dx = dxold
    g, dg = f(x)
    n += 1
    for _ in range(maxit):
        newton_ok = dg != 0.0 and ((x-xh)*dg-g)*((x-xl)*dg-g) < 0.0 \
            and abs(2.0*g) < abs(dxold*dg)
        dxold = dx
        if newton_ok:
            dx = g/dg
            x -= dx
        else:
            dx = 0.5*(xh-xl)
            x = xl+dx
        if abs(dx) < tol*max(abs(x), 1e-300):
            return x, n
        g, dg = f(x)
        n += 1
        if g < 0.0:
            xl = x
        else:
            xh = x
    return x, n


def _outer_zero(derivs, a, b, nsamp, first, default):
    """Amostra dP/drho em (a, b). Se houver dP <= 0, devolve o zero de dP mais
    proximo de a (first=True: espinodal do vapor) ou de b (first=False:
    espinodal do liquido); senao devolve default."""
    h = (b-a)/nsamp
    rs = [a+h*(i+1) for i in range(nsamp-1)]
    neg = [i for i, r in enumerate(rs) if derivs(r)[1] <= 0.0]
    n = len(rs)
    if not neg:
        return default, n
    f2 = lambda r: (lambda d: (d[1], d[2]))(derivs(r))
    if first:
        i = neg[0]
        lo = rs[i-1] if i > 0 else a
        hi = rs[i]
    else:
        i = neg[-1]
        lo = rs[i]
        hi = rs[i+1] if i+1 < len(rs) else b
    if derivs(lo)[1]*derivs(hi)[1] > 0.0:
        return default, n+2
    z, k = _rtsafe(f2, lo, hi, 1e-11)
    return z, n+2+k


def _quadratic_root(derivs, Ps, lo, hi, tol, maxit=100):
    """Etapa 3: raiz de P(rho) = Ps em [lo, hi] onde P e monotona crescente.
    Passo do modelo quadratico P + P' d + P''/2 d^2 = Ps (ordem 3 longe de
    raizes duplas e robusto perto delas), salvaguardado por bissecao."""
    Plo = derivs(lo)[0]-Ps
    Phi = derivs(hi)[0]-Ps
    n = 2
    if Plo > 0.0 or Phi < 0.0:
        raise ValueError('raiz nao isolada na etapa 3')
    x = 0.5*(lo+hi)
    for _ in range(maxit):
        P, dP, d2P = derivs(x)[:3]
        n += 1
        f = P-Ps
        if f == 0.0:
            return x, n
        if f < 0.0:
            lo = x
        else:
            hi = x
        # raiz do modelo quadratico mais proxima de x
        step = None
        if dP > 0.0:
            disc = dP*dP-2.0*d2P*f
            if disc >= 0.0:
                # forma estavel: d = -2f / (dP + sign(dP) sqrt(disc))
                step = -2.0*f/(dP+math.sqrt(disc))
            else:
                step = -f/dP
        if step is not None and abs(step) <= tol*abs(x):
            # passo abaixo da tolerancia: convergiu (mesmo que x+step caia
            # na borda do colchete por arredondamento)
            return min(max(x+step, lo), hi), n
        xn = x+step if step is not None else 0.5*(lo+hi)
        if not (lo < xn < hi):
            xn = 0.5*(lo+hi)
        if abs(xn-x) < tol*max(abs(xn), 1e-300):
            return xn, n
        x = xn
    return x, n


def topliss_density(derivs, Ps, phase, rho_lim, tol=1e-13, step=0.05,
                    rho_eps=1e-4, guard=100):
    """Raiz de densidade de P(rho) = Ps para a fase pedida.

    derivs  : r -> (P, dP/dr, d2P/dr2[, d3P/dr3])
    Ps      : pressao especificada
    phase   : 'vap' ou 'liq'
    rho_lim : densidade onde P -> infinito (empacotamento maximo). Para uma
              EOS sem polo (MBWR), o limite superior do dominio de validade.
    step    : fracao da distancia ate rho_lim em cada passo da busca de rho_ub
    guard   : no. de amostras de dP/drho no intervalo final (0 desliga). Nao
              faz parte do artigo; protege contra EOS com mais de um laco.

    Devolve ToplissResult. status:
      'ok'           raiz da fase pedida encontrada
      'wrong_root'   curva tipo A, mas Ps fora do ramo pedido: so existe a
                     raiz da outra fase (rho = None)
      'no_bound'     nao achou rho_ub com dP>0 e P>Ps abaixo de rho_lim
      'assumption'   a forma de dP/drho viola a hipotese do artigo de um
                     jeito que impede isolar a raiz (rho = None)
    """
    if phase not in ('vap', 'liq'):
        raise ValueError("phase deve ser 'vap' ou 'liq'")
    has3 = len(derivs(0.5*rho_lim)) > 3
    out = ToplissResult(rho=None, status=None, curve=None, phase=phase,
                        rho_infl=None, rho_ext=None, bounds=None, n_eval=0,
                        guarded=False)

    # ---- limite superior: passos a partir de 0.4 rho_lim -----------------
    rho_ub = 0.4*rho_lim
    n = 0
    while True:
        P, dP = derivs(rho_ub)[:2]
        n += 1
        if dP > 0.0 and P > Ps:
            break
        rho_ub += step*(rho_lim-rho_ub)
        if rho_lim-rho_ub < 1e-9*rho_lim:
            out.update(status='no_bound', n_eval=n)
            return out
    rho_lb = 0.0

    # ---- preliminar: curvatura de P em rho -> 0 ---------------------------
    d2P0 = derivs(rho_eps*rho_lim)[2]
    n += 1
    if d2P0 > 0.0:
        out.curve = 'C'
    else:
        # ---- etapa 1: minimo de dP/drho -----------------------------------
        if derivs(rho_ub)[2] <= 0.0:
            # d2P nao troca de sinal em [0, rho_ub]: dP/drho tem mais de um
            # extremo (MBWR a T* baixa) ou o rho_ub caiu alem de um maximo
            # de dP/drho
            out.update(status='assumption', n_eval=n+1,
                       bounds=(rho_lb, rho_ub))
            return out
        if has3:
            f1 = lambda r: (lambda d: (d[2], d[3]))(derivs(r))
        else:
            f1 = lambda r: (derivs(r)[2], 0.0)       # vira bissecao pura
        rho_infl, k = _rtsafe(f1, rho_eps*rho_lim, rho_ub, 1e-8)
        n += k
        out.rho_infl = rho_infl
        dP_infl = derivs(rho_infl)[1]
        n += 1
        if dP_infl > 0.0:
            out.curve = 'B'
        else:
            out.curve = 'A'
            # ---- etapa 2: extremo de P no ramo pedido ----------------------
            f2 = lambda r: (lambda d: (d[1], d[2]))(derivs(r))
            if phase == 'vap':
                rho_ext, k = _rtsafe(f2, rho_lb, rho_infl, 1e-11)
            else:
                rho_ext, k = _rtsafe(f2, rho_infl, rho_ub, 1e-11)
            n += k
            if guard:
                # com mais de um laco, o extremo achado pode ser interno; o
                # ramo pedido termina na espinodal MAIS EXTERNA
                if phase == 'vap':
                    rho_ext, k = _outer_zero(derivs, rho_lb, rho_ext, guard,
                                             first=True, default=rho_ext)
                else:
                    rho_ext, k = _outer_zero(derivs, rho_ext, rho_ub, guard,
                                             first=False, default=rho_ext)
                n += k
            out.rho_ext = rho_ext
            P_ext = derivs(rho_ext)[0]
            n += 1
            if phase == 'vap':
                if P_ext < Ps:
                    out.update(status='wrong_root', n_eval=n)
                    return out
                rho_ub = rho_ext
            else:
                if P_ext > Ps:
                    out.update(status='wrong_root', n_eval=n)
                    return out
                rho_lb = rho_ext

    # ---- guarda (nao esta no artigo) ---------------------------------------
    # A etapa 3 SUPOE P monotona em [rho_lb, rho_ub]. Se a EOS tem mais laços
    # do que o artigo admite (EOS multiparametricas como a de Thol a T* baixa
    # tem dois maximos e dois minimos de P), o extremo achado na etapa 2 pode
    # ser um laco interno. Amostramos dP/drho no intervalo; achando dP <= 0,
    # o intervalo e reduzido a partir do lado certo: o vapor termina na
    # PRIMEIRA espinodal (menor zero de dP), o liquido comeca na ULTIMA.
    if guard:
        h = (rho_ub-rho_lb)/guard
        rs = [rho_lb+h*(i+1) for i in range(guard-1)]
        neg = [i for i, r in enumerate(rs) if derivs(r)[1] <= 0.0]
        n += len(rs)
        if neg:
            out.guarded = True
            f2 = lambda r: (lambda d: (d[1], d[2]))(derivs(r))
            if phase == 'vap':
                i = neg[0]
                a = rs[i-1] if i > 0 else rho_lb
                rho_ub, k = _rtsafe(f2, a, rs[i], 1e-11)
                n += k
                if derivs(rho_ub)[0] < Ps:
                    out.update(status='wrong_root', rho_ext=rho_ub, n_eval=n+1)
                    return out
            else:
                i = neg[-1]
                b = rs[i+1] if i+1 < len(rs) else rho_ub
                rho_lb, k = _rtsafe(f2, rs[i], b, 1e-11)
                n += k
                if derivs(rho_lb)[0] > Ps:
                    out.update(status='wrong_root', rho_ext=rho_lb, n_eval=n+1)
                    return out
            out.rho_ext = rho_ub if phase == 'vap' else rho_lb

    # ---- etapa 3: raiz no intervalo monotono ------------------------------
    rho, k = _quadratic_root(derivs, Ps, rho_lb, rho_ub, tol)
    n += k
    out.update(rho=rho, status='ok', bounds=(rho_lb, rho_ub), n_eval=n)
    return out


def check_assumption(derivs, rho_max, n=20000):
    """Conta os extremos de dP/drho (zeros de d2P/drho2) e de P em
    (0, rho_max]. A hipotese do artigo e: no maximo UM minimo de dP/drho e
    nenhum maximo. Devolve dict com as posicoes e um booleano."""
    rs = [rho_max*(i+1)/n for i in range(n)]
    d = [derivs(r)[:3] for r in rs]
    ext_dP, ext_P = [], []
    for i in range(n-1):
        if d[i][2]*d[i+1][2] < 0.0:
            ext_dP.append((rs[i], 'min' if d[i][2] < 0.0 else 'max'))
        if d[i][1]*d[i+1][1] < 0.0:
            ext_P.append((rs[i], 'max' if d[i][1] > 0.0 else 'min'))
    kinds = [k for _, k in ext_dP]
    ok = kinds.count('min') <= 1 and kinds.count('max') == 0
    return dict(ok=ok, extrema_dP=ext_dP, extrema_P=ext_P)
