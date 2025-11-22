import math
import numpy as np
import matplotlib.pyplot as plt


def Theta(x, a=1e-2):
    return (x + np.sqrt(x**2 + a))/2

def dTheta(x, a=1e-2):
    return (1 + x/np.sqrt(x**2 + a))/2 

def ddTheta(x, a=1e-2):
    return a/(2*np.sqrt(x**2 + a)*(x**2 + a))

def z(m, delta, M, Q, q, v, u, y):
    return y*m*M + delta*np.sqrt(Q)*v[:, None] + delta*np.sqrt(q-Q)*u[None, :]

def Phi(z):
    phi   = np.tanh(z)
    return phi

def DPhi(z):
    dphi  = 1 - np.tanh(z)**2
    return dphi

def DDPhi(z):
    ddphi = -2*np.tanh(z)*(1 - np.tanh(z)**2)
    return ddphi

def DH(y1, y2, y3, z1, z2, z3, dF):
    sigma12 = (y1*y2 + 1)/2.0
    sigma13 = (y1*y3 + 1)/2.0

    sign = sigma12 * (1-sigma13)

    D12 = Phi(z1) - Phi(z2)
    D13 = Phi(z1) - Phi(z3)
    inp = D12**2 - D13**2 + dF

    H = sign * Theta(inp)

    H1 = sign * dTheta(inp) * (2*D12*DPhi(z1) - 2*D13*DPhi(z1))
    H2 = sign * dTheta(inp) * (-2*D12*DPhi(z2))
    H3 = sign * dTheta(inp) * (2*D13*DPhi(z3))

    H11 = sign * ddTheta(inp) * (2*D12*DPhi(z1) - 2*D13*DPhi(z1)) ** 2\
        + sign * dTheta(inp) * (2*D12*DDPhi(z1) - 2*D13*DDPhi(z1))

    H22 = sign * ddTheta(inp) * (-2*D12*DPhi(z2)) ** 2\
        + sign * dTheta(inp) * (2*DPhi(z2)**2 - 2*D12*DDPhi(z2))

    H33 = sign * ddTheta(inp) * (2*D13*DPhi(z3))**2 \
        + sign * dTheta(inp) * (-2*DPhi(z3)**2 + 2*D13*DDPhi(z3))

    return H, H1, H2, H3, H11, H22, H33

def update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w):
    temp_a = 2*q_hat - Q_hat + beta*lambda_w
    
    q = 1/temp_a + (M_hat**2-Q_hat)/temp_a**2
    Q = (M_hat**2 - Q_hat) / temp_a**2
    M = - M_hat / temp_a

    return q, Q, M

def update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2, v3, u3):
    q_hat = 0
    Q_hat = 0
    M_hat = 0
    for y1 in [1, -1]:
        y2 = y1
        y3 = -y1

        z1 = z(m, delta, M, Q, q, v1, u1, y1)
        z2 = z(m, delta, M, Q, q, v2, u2, y2)
        z3 = z(m, delta, M, Q, q, v3, u3, y3)

        H, H1, H2, H3, H11, H22, H33 = DH(y1, y2, y3, z1, z2, z3, dF)

        e = - beta * H
        e_shift = e - np.max(e, axis=1, keepdims=True)
        w = np.exp(e_shift)
        w /= np.sum(w, axis=1, keepdims=True)

        E_H1 = np.sum(H1 * w, axis=1)
        E_H2 = np.sum(H2 * w, axis=1)
        E_H3 = np.sum(H3 * w, axis=1)

        E_H11 = np.sum(H11 * w, axis=1)
        E_H22 = np.sum(H22 * w, axis=1)
        E_H33 = np.sum(H33 * w, axis=1)

        E_H1_sq = np.sum((H1**2) * w, axis=1)
        E_H2_sq = np.sum((H2**2) * w, axis=1)
        E_H3_sq = np.sum((H3**2) * w, axis=1)

        dq = np.mean((E_H11 + E_H22 + E_H33) - beta * (E_H1_sq + E_H2_sq + E_H3_sq))
        dQ = np.mean((E_H1**2) + (E_H2**2) + (E_H3**2))
        dM = np.mean(y1 * E_H1 + y2 * E_H2 + y3 * E_H3)

        q_hat += dq
        Q_hat += dQ
        M_hat += dM

    q_hat *= alpha * beta * delta**2 / 2
    Q_hat *= - alpha * beta**2 * delta**2
    M_hat *= alpha * beta * M

    return q_hat/2, Q_hat/2, M_hat/2


class AdamOptimizer:
    def __init__(self, 
        lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8,
        decay_type='inverse', decay_rate=0.01, step_size=100, gamma=0.9
    ):
        self.lr0 = lr
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.decay_type = decay_type
        self.decay_rate = decay_rate
        self.step_size = step_size
        self.gamma = gamma
        self.m = {}
        self.v = {}
        self.t = 0

    def get_lr(self):
        self.t += 1
        if self.decay_type == 'none':
            return self.lr0
        elif self.decay_type == 'inverse':
            return self.lr0 / (1 + self.decay_rate * self.t)
        elif self.decay_type == 'exponential':
            return self.lr0 * np.exp(-self.decay_rate * self.t)
        elif self.decay_type == 'step':
            return self.lr0 * (self.gamma ** (self.t // self.step_size))
        else:
            raise ValueError(f"未知 decay_type: {self.decay_type}")

    def update(self, params, grads):
        lr_t = self.get_lr()
        new_params = {}

        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])

            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (grads[k] ** 2)

            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)

            new_params[k] = params[k] + lr_t * m_hat / (np.sqrt(v_hat) + self.eps)

        return new_params
    
def relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed, max_restart, verbose):
    np.random.seed(seed)

    v1 = np.random.randn(sample_num)
    u1 = np.random.randn(sample_num)
    v2 = np.random.randn(sample_num)
    u2 = np.random.randn(sample_num)
    v3 = np.random.randn(sample_num)
    u3 = np.random.randn(sample_num)

    restart_count = 0

    while True: 
        M = 0.1*np.random.rand() + 1.5
        Q = np.random.rand() + 2.0
        q = np.abs(0.01*np.random.rand()) + Q + 0.5

        if verbose:
            print(f"\n[Restart #{restart_count}] 初始化: M={M:.3f}, Q={Q:.3f}, q={q:.3f}")

        iteration = 0
        converged = False

        opt = AdamOptimizer(lr=lr)

        while iteration < 10000:
            iteration += 1
            try:
                q_hat, Q_hat, M_hat = update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2, v3, u3)
                dq, dQ, dM = update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w)

                if np.any(np.isnan([dq, dQ, dM, Q_hat, q_hat, M_hat])):
                    raise FloatingPointError("NaN detected")

                # damping = 0.01

                # q_new = (1 - damping) * q + damping * dq
                # Q_new = (1 - damping) * Q + damping * dQ
                # M_new = (1 - damping) * M + damping * dM

                grads = {'Q': dQ - Q, 'q': dq - q, 'M': dM - M}
                params = opt.update({'Q': Q, 'q': q, 'M': M}, grads)
                Q_new, q_new, M_new = params['Q'], params['q'], params['M']

                Q_es = abs(Q - Q_new)
                q_es = abs(q - q_new)
                M_es = abs(M - M_new)

                if np.max([Q_es, q_es, M_es]) < 1e-3:
                    converged = True
                    Q, q, M = Q_new, q_new, M_new
                    break

                Q, q, M = Q_new, q_new, M_new

                if verbose and iteration % 50 == 0:
                    print(f"[Iter {iteration:4d}] Q={Q:.6f}, q={q:.6f}, M={M:.6f}, Q_hat={Q_hat:.6f}, q_hat={q_hat:.6f}, M_hat={M_hat:.6f}")

            except FloatingPointError as e:
                if verbose:
                    print(f"⚠️ {str(e)} → 重启初始化...")
                break

        if converged:
            if verbose:
                print(f"\n✅ 收敛成功 after {iteration} iterations.")
            return Q, q, M

        restart_count += 1
        if restart_count > max_restart:
            raise RuntimeError("多次重启后仍未收敛，请检查参数或模型稳定性。")
        
        np.random.seed(seed + restart_count)

def stable_relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed, max_restart, verbose, repeat, M_threshold):
    M_list = []
    Q_list = []
    q_list = []

    for i in range(repeat):
        try:
            Q, q, M = relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed+i, max_restart, verbose)
            if abs(M) > M_threshold and not np.isnan(M):
                print(f"✅ 第 {i+1} 次运行有效: M={M:.6f}  Q={Q:.6f}  q={q:.6f}")
                M_list.append(M)
                Q_list.append(Q)
                q_list.append(q)
            else:
                print(f"⚠️ 第 {i+1} 次运行为平庸解: M={M:.6f}  Q={Q:.6f}  q={q:.6f}")
                continue
        except Exception as e:
            print(f"❌ 第 {i+1} 次运行出错: {e}")
            continue

    if len(M_list) == 0:
        print("⚠️ 全部为平庸解 (M≈0)")
        return Q, q, M
    
    return np.mean(Q_list), np.mean(q_list), np.mean(M_list)


def epsilon_g(q, M, m, delta, dF, sample_num=10000):
    epsi_g = 0
    Dg = 0
    for y1 in [1,-1]:
        y2 = y1
        y3 = -y1

        z1 = np.random.normal(loc=y1*m*M, scale=delta*np.sqrt(q), size=sample_num)
        z2 = np.random.normal(loc=y2*m*M, scale=delta*np.sqrt(q), size=sample_num)
        z3 = np.random.normal(loc=y3*m*M, scale=delta*np.sqrt(q), size=sample_num)

        inp = (Phi(z1) - Phi(z2))**2 - (Phi(z1) - Phi(z3))**2 + dF
        L = np.mean(Theta(inp)) 
        epsi_g += L

        Dg += np.mean(np.abs(Phi(z1)-Phi(z3)))

    return epsi_g/2, Dg/2

def acc(M, m, delta, q):
    return 0.5*(1-math.erf(M*m/(delta*np.sqrt(2*q))))

################################
#  Main Execution and Plotting
################################

def main(m, delta, alpha, beta, dF_list, lambda_w, lr, sample_num, seed, max_restart, verbose, repeat, M_threshold):
    e_g_list = []
    d_g_list = []
    acc_list = []

    for i, dF in enumerate(dF_list):
        print(f"\n=== {i+1}/{len(dF_list)} === Running for dF = {dF:.3f}")

        _, q, M = stable_relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed, max_restart, verbose, repeat, M_threshold)

        e_g, d_g = epsilon_g(q, M, m, delta, dF)  # DC: q or Q
        e_g_list.append(e_g)
        d_g_list.append(d_g)

        accuracy = acc(M, m, delta, q)
        acc_list.append(accuracy)

        print(f"e_g={e_g:.4f}, d_g={d_g:.4f}, acc={accuracy:.4f}")

    return e_g_list, d_g_list, acc_list


def plot_results(dF_list, e_g_list, d_g_list, acc_list, save_path=None):
    plt.figure(figsize=(15, 4))

    plt.subplot(1, 3, 1)
    plt.plot(dF_list, e_g_list, marker='o')
    plt.xlabel('dF')
    plt.ylabel('Generalization Error')

    plt.subplot(1, 3, 2)
    plt.plot(dF_list, d_g_list, marker='o', color='orange')
    plt.xlabel('dF')
    plt.ylabel('Average Distance')

    plt.subplot(1, 3, 3)
    plt.plot(dF_list, acc_list, marker='o', color='green')
    plt.xlabel('dF')
    plt.ylabel('Accuracy')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    else:
        plt.show()

if __name__ == "__main__":
    m = 1.0
    delta = 0.5
    alpha = 2.5
    beta = 20.0
    dF_list = np.linspace(0.1, 5.0, 20)
    lambda_w = 0.05
    lr = 0.01
    #sample_num = 200
    seed = 42
    max_restart = 5
    verbose = False
    repeat = 5
    M_threshold = 1e-3

    sample_num = 600

    for loop in range(10):
        seed = 42 + loop * 10
        e_g_list, d_g_list, acc_list = main(m, delta, alpha, beta, dF_list, lambda_w, lr, sample_num, seed, max_restart, verbose, repeat, M_threshold)
        plot_results(dF_list, e_g_list, d_g_list, acc_list, save_path=f"./sample{sample_num}_loop{loop}.png")