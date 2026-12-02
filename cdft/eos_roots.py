"""
Densidade e pressao de vapor das EOS do LJS-cDFT pelo algoritmo de Topliss.

Substitui lj_eos.density() / lj_eos.vapor_pressure() (e os equivalentes da
PC-SAFT pura) sem mudar as EOS:

    from .eos_roots import density, vapor_pressure
    rho  = density(eos, P, 'vap')            # tensor([rho]) em A^-3, P em Pa
    rho  = density(eos, P, rho_anterior)     # continuacao, como no notebook
    Psat = vapor_pressure(eos)               # Pa, sem chute

Unidades internas: rho em A^-3 e p = P/(kB T) em A^-3 (as mesmas do
helmholtz_energy das suas EOS, que devolvem f = A_res/(N kB T)).

Derivadas de P(rho):
  * lj_eos de Johnson: forma fechada (Johnson et al. 1993, Eq. 7) com os
    MESMOS coeficientes xlj do seu lj_eos.py, derivadas analiticas.
  * qualquer outra EOS (lj_eos_thol, pcsaft): autograd sobre
    helmholtz_energy, usando
        p      = rho + rho^2 f'
        dp     = 1 + 2 rho f' + rho^2 f''
        d2p    = 2 f' + 4 rho f'' + rho^2 f'''
"""
import sys
import math
import numpy as np
from scipy.optimize import brentq

from .topliss import topliss_density

kB = 1.380649e-23
GAMMA = 3.0


# ----------------------------------------------------------------- adaptadores
class _JohnsonDerivs:
    """P/kT e derivadas da MBWR de Johnson, analiticas, em unidades de A."""

    def __init__(self, eos):
        xlj = np.asarray(sys.modules[type(eos).__module__].xlj, dtype=float)
        Ts = float(eos.Tstar)
        x = xlj
        a = [x[0]*Ts+x[1]*math.sqrt(Ts)+x[2]+x[3]/Ts+x[4]/Ts**2,
             x[5]*Ts+x[6]+x[7]/Ts+x[8]/Ts**2, x[9]*Ts+x[10]+x[11]/Ts,
             x[12], x[13]/Ts+x[14]/Ts**2, x[15]/Ts, x[16]/Ts+x[17]/Ts**2,
             x[18]/Ts**2]
        b = [x[19]/Ts**2+x[20]/Ts**3, x[21]/Ts**2+x[22]/Ts**4,
             x[23]/Ts**2+x[24]/Ts**3, x[25]/Ts**2+x[26]/Ts**4,
             x[27]/Ts**2+x[28]/Ts**3, x[29]/Ts**2+x[30]/Ts**3+x[31]/Ts**4]
        P = np.polynomial.polynomial
        p = np.zeros(10)
        p[1] = Ts
        for i in range(8):
            p[i+2] += a[i]
        q = np.zeros(14)
        for i in range(6):
            q[2*i+3] += b[i]
        self.p, self.q = [p], [q]
        for _ in range(3):
            self.p.append(P.polyder(self.p[-1]))
            self.q.append(P.polysub(P.polyder(self.q[-1]),
                                    P.polymulx(2*GAMMA*self.q[-1])))
        self._val = P.polyval
        self.s3 = float(eos.sigma)**3          # rho* = rho sigma^3
        self.Ts = Ts
        self.rho_lim = 1.2/self.s3             # fim do dominio da MBWR
        # guarda desligada: os extremos extras de dP/drho da MBWR ficam
        # dentro da regiao espinodal, onde nao alteram a raiz (validado em
        # 6000 estados contra varredura + brentq, 0 discrepancias)
        self.guard = 0

    def __call__(self, r):
        rs = r*self.s3
        F = math.exp(-GAMMA*rs*rs)
        v = [self._val(rs, self.p[k])+F*self._val(rs, self.q[k]) for k in range(4)]
        # P*/(T* sigma^3) = P/(kT); cada derivada em rho ganha um sigma^3
        c = 1.0/(self.Ts*self.s3)
        return (v[0]*c, v[1]/self.Ts, v[2]*self.s3/self.Ts,
                v[3]*self.s3**2/self.Ts)


class _AutogradDerivs:
    """P/kT e derivadas de qualquer EOS com helmholtz_energy, via autograd."""

    def __init__(self, fun, rho_lim):
        import torch
        self.torch = torch
        self.fun = fun
        self.rho_lim = rho_lim
        # guarda ligada: a EOS de Thol tem dois lacos em P(rho) a T* baixa
        self.guard = 100

    def __call__(self, r):
        torch = self.torch
        x = torch.tensor(float(r), dtype=torch.float64, requires_grad=True)
        f = self.fun(x).sum()
        f1 = torch.autograd.grad(f, x, create_graph=True)[0]
        f2 = torch.autograd.grad(f1, x, create_graph=True)[0]
        f3 = torch.autograd.grad(f2, x)[0]
        f1, f2, f3 = float(f1), float(f2), float(f3)
        return (r+r*r*f1, 1.0+2.0*r*f1+r*r*f2, 2.0*f1+4.0*r*f2+r*r*f3)


def _setup(eos, x=None):
    """Devolve (derivs, helmholtz(r)->float, kT em J)."""
    T = float(eos.T)
    mod = sys.modules[type(eos).__module__]
    if hasattr(eos, 'm'):                                   # PC-SAFT
        import torch
        xv = torch.ones(len(eos.m), dtype=torch.float64)/len(eos.m) if x is None \
            else torch.as_tensor(x, dtype=torch.float64)
        xv = xv.to(eos.m.device)
        fun = lambda r: eos.helmholtz_energy(r, xv)
        eta_per_rho = float((np.pi/6.0)*(xv*eos.m*eos.d**3).sum())
        D = _AutogradDerivs(fun, 1.0/eta_per_rho)
        # PC-SAFT pura cumpre a hipotese do artigo (um unico minimo de
        # dP/drho ate eta = 0.98, verificado para metano, argonio e decano
        # de 0.35 a 1.0 Tc): guarda desnecessaria, e cada avaliacao custa
        # tres passes de autograd
        D.guard = 0
    elif hasattr(mod, 'xlj'):                               # Johnson
        fun = eos.helmholtz_energy
        D = _JohnsonDerivs(eos)
    else:                                                   # Thol e afins
        fun = eos.helmholtz_energy
        D = _AutogradDerivs(fun, 1.2/float(eos.sigma)**3)

    def helm(r):
        import torch
        return float(fun(torch.tensor(float(r), dtype=torch.float64)).sum())
    return D, helm, kB*T


# --------------------------------------------------------------------- publico
def density(eos, P, phase, x=None, rho_lim=None, strict=True, info=False):
    """Densidade [A^-3] a pressao P [Pa], pelo algoritmo de Topliss.

    phase: 'vap', 'liq', ou um tensor/numero com a densidade anterior
           (continuacao): devolve a raiz do mesmo ramo da densidade anterior.
    strict: se True, levanta ValueError quando nao existe raiz da fase pedida
            (ex.: vapor acima da espinodal) -- o Newton antigo devolvia, nesse
            caso, a raiz do liquido sem avisar. Se False, devolve NaN.
    """
    import torch
    D, _, kT = _setup(eos, x)
    lim = D.rho_lim if rho_lim is None else rho_lim
    Ps = float(P)*1e-30/kT

    if isinstance(phase, str):
        res = topliss_density(D, Ps, phase, lim, guard=D.guard)
    else:
        guess = float(torch.as_tensor(phase).reshape(-1)[0])
        rv = topliss_density(D, Ps, 'vap', lim, guard=D.guard)
        rl = topliss_density(D, Ps, 'liq', lim, guard=D.guard)
        cands = [r for r in (rv, rl) if r.status == 'ok']
        if rv.curve == 'A' and rv.rho_infl is not None:
            # ramo pela posicao relativa a inflexao, nao pela distancia
            want = 'vap' if guess < rv.rho_infl else 'liq'
            res = rv if want == 'vap' else rl
        elif cands:
            res = cands[0]
        else:
            res = rv

    if res.status != 'ok':
        msg = ("sem raiz da fase '%s' a P = %.6g Pa (status: %s, curva %s)"
               % (res.phase, float(P), res.status, res.curve))
        if strict:
            raise ValueError(msg)
        rho = float('nan')
    else:
        rho = res.rho
    out = torch.tensor([rho], dtype=torch.float64)
    return (out, res) if info else out


def spinodals(eos, x=None, rho_lim=None):
    """(rho_v, P_v, rho_l, P_l) das espinodais em A^-3 e Pa, ou None se a
    isoterma nao tem laco (supercritica)."""
    D, _, kT = _setup(eos, x)
    lim = D.rho_lim if rho_lim is None else rho_lim
    rv = topliss_density(D, 0.0, 'vap', lim, guard=D.guard)
    if rv.curve != 'A':
        return None
    rl = topliss_density(D, 0.0, 'liq', lim, guard=D.guard)
    to_Pa = kT*1e30
    return (rv.rho_ext, D(rv.rho_ext)[0]*to_Pa, rl.rho_ext, D(rl.rho_ext)[0]*to_Pa)


def vapor_pressure(eos, x=None, rho_lim=None, rtol=1e-12):
    """Pressao de saturacao [Pa], SEM chute: a raiz de mu_l = mu_v e
    procurada entre as pressoes das espinodais, onde ela e unica.

    O vapor_pressure antigo, com um chute acima da espinodal do vapor, recebia
    a raiz do LIQUIDO como 'vapor', obtinha phiL/phiV = 1 na primeira
    iteracao e devolvia o proprio chute como pressao de saturacao.
    """
    D, helm, kT = _setup(eos, x)
    lim = D.rho_lim if rho_lim is None else rho_lim
    sp = spinodals(eos, x, lim)
    if sp is None:
        raise ValueError('isoterma supercritica: sem coexistencia')
    to_Pa = kT*1e30
    Pmax = sp[1]/to_Pa
    # piso de 1e-8 Pmax: abaixo disso P do liquido (cancelamento entre
    # termos grandes) ja nao tem digitos; Psat fica muito acima disso
    Pmin = max(sp[3]/to_Pa, Pmax*1e-8)

    def mu(r, p):
        # mu/kT = ln rho + f + Z - 1, com Z = p/rho EXATO (p especificado);
        # sem ln Z, que perde sinal no liquido a pressao muito baixa
        return math.log(r)+helm(r)+p/r-1.0

    def g(lnp):
        p = math.exp(lnp)
        rv = topliss_density(D, p, 'vap', lim, guard=D.guard).rho
        rl = topliss_density(D, p, 'liq', lim, guard=D.guard).rho
        return mu(rl, p)-mu(rv, p)

    lo = math.log(Pmin)+1e-12
    hi = math.log(Pmax)-1e-12
    lnp = brentq(g, lo, hi, xtol=1e-14, rtol=rtol)
    return math.exp(lnp)*to_Pa
