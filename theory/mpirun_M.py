import numpy as np
import math
from itertools import product

# 激活函数及其导数
def Theta(x, a=1e-2):
    y = (x + np.sqrt(x**2 + a))/2

    return y

def dTheta(x, a=1e-2):
    dy = (1 + x/np.sqrt(x**2 + a))/2

    return dy

def ddTheta(x, a=1e-2):
    ddy = a/(2*np.sqrt(x**2 + a)*(x**2 + a))

    return ddy

def z(m, delta, M, Q, q, v, u, y):
    return m*y*M + np.add.outer(delta*np.sqrt(Q)*v, delta*np.sqrt(q - Q)*u)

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

    D12 = Phi(z1)-Phi(z2)
    D13 = Phi(z1)-Phi(z3)
    inp = D12**2 - D13**2 + dF


    # 计算H
    H = sigma12 * (1-sigma13) * Theta(inp)

    H1 = sigma12 * (1-sigma13) * dTheta(inp) * (2*D12*DPhi(z1) - 2*D13*DPhi(z1))
    H2 = sigma12 * (1-sigma13) * dTheta(inp) * (-2*D12*DPhi(z2))
    H3 = sigma12 * (1-sigma13) * dTheta(inp) * (2*D13*DPhi(z3))

    H11 = sigma12 * (1-sigma13) * ddTheta(inp) * (2*D12*DPhi(z1) - 2*D13*DPhi(z1)) ** 2\
        + sigma12 * (1-sigma13) * dTheta(inp) * (2*D12*DDPhi(z1) - 2*D13*DDPhi(z1))
    H22 = sigma12 * (1-sigma13) * ddTheta(inp) * (-2*D12*DPhi(z2)) ** 2\
        + sigma12 * (1-sigma13) * dTheta(inp) * (2*DPhi(z2)**2 - 2*D12*DDPhi(z2))
    H33 = sigma12 * (1-sigma13) * ddTheta(inp) * (2*D13*DPhi(z3))**2 \
        + sigma12 * (1-sigma13) * dTheta(inp) * (-2*DPhi(z3)**2 + 2*D13*DDPhi(z3))

    return H, H1, H2, H3, H11, H22, H33

def update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w):
    temp_a = 2*q_hat - Q_hat + beta*lambda_w
    q = 1/temp_a + (M_hat**2-Q_hat)/ temp_a**2
    Q = (M_hat**2 - Q_hat)/ temp_a**2
    M = -M_hat/ temp_a

    return q, Q, M

def update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2, v3, u3):
    Q_hat = 0
    q_hat = 0
    M_hat = 0
    for y1 in [1, -1]:
        y2 = y1
        y3 = -y1

        z1 = z(m, delta, M, Q, q, v1, u1, y1)
        z2 = z(m, delta, M, Q, q, v2, u2, y2)
        z3 = z(m, delta, M, Q, q, v3, u3, y3)

        H, H1, H2, H3, H11, H22, H33 = DH(y1, y2, y3, z1, z2, z3, dF)

        dQ0 = -alpha * beta**2 * delta**2 * \
            np.mean(
                (np.sum(H1*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))**2 + \
                (np.sum(H2*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))**2 + \
                (np.sum(H3*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))**2
                )

        dq0 = alpha*beta*delta**2 / 2 * \
            np.mean(
                np.sum(
                    (H11 + H22 + H33 - beta * (H1**2 + H2**2 + H3**2))*np.exp(-beta*H)
                    , axis=1) / np.sum(np.exp(-beta*H), axis=1)
                )

        dM0 = alpha*beta*M * \
            np.mean(
                y1 * (np.sum(H1*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1)) +\
                y2 * (np.sum(H2*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1)) +\
                y3 * (np.sum(H3*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))
                )

        Q_hat += dQ0 / 2**3 # 2**3 是因为 y1,y2,y3 各有两个取值，需要进行平均
        q_hat += dq0 / 2**3
        M_hat += dM0 / 2**3


    return Q_hat, q_hat, M_hat

class AdamOptimizer:
    def __init__(self, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8,
                 decay_type='inverse', decay_rate=0.01, step_size=100, gamma=0.9):
        """
        decay_type: 'none', 'inverse', 'exponential', 'step'
        decay_rate: 控制衰减速度 (λ)
        step_size, gamma: 仅用于 step 衰减
        """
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
        """计算当前学习率（带衰减）"""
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
        """
        params: dict, 例如 {'Q': Q, 'q': q, 'M': M}
        grads:  dict, 例如 {'Q': gQ, 'q': gq, 'M': gM}
        """
        lr_t = self.get_lr()
        new_params = {}

        for k in params:
            # 初始化动量与二阶矩
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])

            # 更新动量与方差估计
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (grads[k] ** 2)

            # 偏差修正
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)

            # 参数更新
            new_params[k] = params[k] + lr_t * m_hat / (np.sqrt(v_hat) + self.eps)

        return new_params

def relax(m, delta, alpha, beta, dF, lambda_w, lr=0.01, sample_num=10000, seed=42, max_restart=50, verbose=False):
    np.random.seed(seed)

    v1 = np.random.randn(sample_num)
    u1 = np.random.randn(sample_num)
    v2 = np.random.randn(sample_num)
    u2 = np.random.randn(sample_num)
    v3 = np.random.randn(sample_num)
    u3 = np.random.randn(sample_num)

    restart_count = 0

    while True:  # 主循环，允许多次重启
        # ---------- 随机初始化 ----------
        M = 0.1*np.random.rand() + 1.5
        Q = np.random.rand() + 2.0
        q = np.abs(0.01*np.random.rand()) + Q + 0.5

        if verbose:
            print(f"\n[Restart #{restart_count}] 初始化: M={M:.3f}, Q={Q:.3f}, q={q:.3f}")

        iteration = 0
        converged = False

        opt = AdamOptimizer(lr=lr)

        while iteration < 10000:  # 设定最大迭代步
            iteration += 1

            try:
                # 调用你已有的函数
                Q_hat, q_hat, M_hat = update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2, v3, u3)
                dq, dQ, dM = update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w)

                # 检查数值稳定性
                if np.any(np.isnan([dq, dQ, dM, Q_hat, q_hat, M_hat])):
                    raise FloatingPointError("NaN detected")


                # 计算梯度（与上一次的差）
                grads = {
                    'Q': dQ - Q,
                    'q': dq - q,
                    'M': dM - M,
                }

                # Adam 更新
                params = opt.update({'Q': Q, 'q': q, 'M': M}, grads)
                Q_new, q_new, M_new = params['Q'], params['q'], params['M']

                # 计算收敛误差
                Q_es = abs(Q - Q_new)
                q_es = abs(q - q_new)
                M_es = abs(M - M_new)

                if np.max([Q_es, q_es, M_es]) < 1e-3:
                    converged = True
                    Q, q, M = Q_new, q_new, M_new
                    break

                # 更新参数
                Q, q, M = Q_new, q_new, M_new

                # 调试输出
                if verbose and iteration % 50 == 0:
                    print(f"[Iter {iteration:4d}] Q={Q:.6f}, q={q:.6f}, M={M:.6f}, Q_hat={Q_hat:.6f}, q_hat={q_hat:.6f}, M_hat={M_hat:.6f}")

            except FloatingPointError as e:
                if verbose:
                    print(f"⚠️ {str(e)} → 重启初始化...")
                break  # 跳出内层循环，重新初始化

        # ---------- 收敛检查 ----------
        if converged:
            if verbose:
                print(f"\n✅ 收敛成功 after {iteration} iterations.")
            return Q, q, M

        # ---------- 重启机制 ----------
        restart_count += 1
        if restart_count > max_restart:
            raise RuntimeError("❌ 多次重启后仍未收敛，请检查参数或模型稳定性。")

        # 重设随机种子偏移，防止陷入相同初始化
        np.random.seed(seed + restart_count * 100)

def stable_relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed, repeat=50, M_threshold=0.01):
    """Return the first aligned solution, or the last finite trial if none align."""
    last = None
    for i in range(repeat):
        try:
            Q, q, M = relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed + i, verbose=True)
        except (ArithmeticError, ValueError, RuntimeError) as error:
            print(f"Trial {i + 1} failed: {error}")
            continue
        if np.isfinite([Q, q, M]).all():
            last = (Q, q, M)
            if abs(M) > M_threshold:
                return last
    if last is None:
        raise RuntimeError(f"No finite solution at margin {dF}, delta {delta}, lambda {lambda_w}")
    print("No aligned solution found. Returning the last finite trial.")
    return last


def epsilon_g(Q, M, m, delta, dF, sample_num=10000):
    epsi_g = 0
    D_inter = 0
    D_intra = 0
    for y1 in [1,-1]:
        y2 = y1
        y3 = -y1

        z1 = np.random.normal(loc=y1*m*M, scale=delta*np.sqrt(Q), size=sample_num)
        z2 = np.random.normal(loc=y2*m*M, scale=delta*np.sqrt(Q), size=sample_num)
        z3 = np.random.normal(loc=y3*m*M, scale=delta*np.sqrt(Q), size=sample_num)
        D12 = np.sqrt((Phi(z1)-Phi(z2))**2)
        D13 = np.sqrt((Phi(z1)-Phi(z3))**2)
        inp = D12 - D13 + dF

        D_inter += np.mean(D13)/2
        D_intra += np.mean(D12)/2

        L = np.mean(inp)
        epsi_g += L/8.0

    return epsi_g, D_inter, D_intra

def acc(M, m, delta, q):
    return 0.5*(1-math.erf(M*m/(delta*np.sqrt(2*q))))





import hashlib
import json
import os
from multiprocessing import Pool, cpu_count
import argparse



# -----------------------------
# 单个任务的计算函数（由子进程执行）
# -----------------------------
def run_single_task(dF, delta, epoch, base_seed, lambda_w=0.05):
    """
    并行执行一个 (dF, delta) 的计算，并写入 JSON 文件
    """
    # 每个进程的 seed 不能冲突
    seed = (base_seed + int(epoch + delta * 100000)) % (2**32 - 10000)

    # ====== 进行计算 ======
    m, alpha, beta, lr, sample_num = 1.0, 2.0, 20.0, 0.01, 400
    Q, q, M = stable_relax(m, delta, alpha, beta, dF, lambda_w, lr, sample_num, seed)
    e_g, D_inter, D_intra = epsilon_g(Q, M, m, delta, dF, sample_num)
    acc_val = 1 - acc(M, m, delta, q)

    # ====== 生成文件 hash ======
    hash_input = f"{dF:.6f}_{delta:.6f}_{seed}_{lambda_w:.6f}"
    hash_id = hashlib.sha256(hash_input.encode()).hexdigest()
    json_path = f"./data_M/{hash_id}.json"

    # ====== 写入 JSON ======
    data = {
        "params": {
            "dF": float(dF),
            "delta": float(delta),
            "epoch": int(epoch),
            "m": m,
            "alpha": alpha,
            "beta": beta,
            "lambda_w": lambda_w,
            "lr": lr,
            "sample_num": sample_num,
            "seed": seed
        },
        "results": {
            "e_g": float(e_g),
            "D_inter": float(D_inter),
            "D_intra": float(D_intra),
            "acc": float(acc_val),
            "Q": float(Q),
            "q": float(q),
            "M": float(M)
        }
    }

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)

    return (dF, delta, e_g, D_inter, D_intra, acc_val, json_path)


# -----------------------------
# 主程序：多进程并行
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan margin, noise and regularization")
    parser.add_argument("--lambda-w", nargs="+", type=float, default=[0.05])
    parser.add_argument("--margin", nargs="+", type=float, default=np.linspace(0.01, 5.0, 20).tolist())
    parser.add_argument("--delta", nargs="+", type=float, default=np.linspace(0.01, 2.5, 100).tolist())
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=cpu_count())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.repeats < 1:
        parser.error("jobs and repeats must be positive")
    count = len(args.margin) * len(args.delta) * args.repeats * len(args.lambda_w)
    print(f"Tasks: {count}")
    if args.dry_run:
        raise SystemExit(0)
    os.makedirs("./data_M", exist_ok=True)
    tasks = product(args.margin, args.delta, range(args.repeats), [args.seed], args.lambda_w)
    with Pool(min(count, args.jobs)) as pool:
        for dF, delta, e_g, D_inter, D_intra, acc_val, path in pool.starmap(run_single_task, tasks):
            print(f"[DONE] dF={dF:.3f}, delta={delta:.3f} saved to {path}")
