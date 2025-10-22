import numpy as np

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
    return m*y*M + np.outer(delta*np.sqrt(Q)*v, delta*np.sqrt(q - Q)*u)

def Phi(z):
    phi   = np.tanh(z)
    return phi

def DPhi(z):
    dphi  = 1 - np.tanh(z)**2
    return dphi

def DDPhi(z):
    ddphi = -2*np.tanh(z)*(1 - np.tanh(z)**2)
    return ddphi

def DH(y1, y2, z1, z2, dF):

    #
    sigma = (y1*y2 + 1)/2.0

    D = np.sqrt((Phi(z1)-Phi(z2))**2)
    inp = dF - D**2

    # 计算H
    H = (sigma/2)*D**2 + ((1-sigma)/2)*Theta(inp)
    
    H1 = sigma*D*DPhi(z1) - D*(1-sigma)*dTheta(inp)*DPhi(z1)
    H2 = -sigma*D*DPhi(z2) + D*(1-sigma)*dTheta(inp)*DPhi(z2) 
    H11 = sigma * (DPhi(z1)**2 +D * DDPhi(z1)) - \
        (1-sigma) * (-2*D**2*ddTheta(inp) * DPhi(z1)**2 +dTheta(inp)*(DPhi(z1)**2+D*DDPhi(z1)))
    H22 = sigma * (DPhi(z2)**2 - D * DDPhi(z2)) +\
        (1-sigma) * (2*D**2*ddTheta(inp) * DPhi(z2)**2 - dTheta(inp)*(DPhi(z2)**2-D*DDPhi(z2)))

     
    return H, H1, H2, H11, H22

def update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w):
    temp_a = 2*q_hat - Q_hat + beta*lambda_w
    q = 1/temp_a + (M_hat**2-Q_hat)/ temp_a**2
    Q = (M_hat**2 - Q_hat)/ temp_a**2
    M = -M_hat/ temp_a

    return q, Q, M

def update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2):
    Q_hat = 0
    q_hat = 0
    M_hat = 0
    for y1 in [1, -1]:
        for y2 in [1, -1]:
            z1 = z(m, delta, M, Q, q, v1, u1, y1)
            z2 = z(m, delta, M, Q, q, v2, u2, y2)

            H, H1, H2, H11, H22 = DH(y1, y2, z1, z2, dF)

            dQ0 = -alpha * beta**2 * delta**2 * \
                np.mean(
                    (np.sum(H1*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))**2 + \
                    (np.sum(H2*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))**2
                    )
           
            dq0 = alpha*beta*delta**2 / 2 * \
                np.mean(
                    np.sum(
                        (H11 + H22 - beta * (H1**2 + H2**2))*np.exp(-beta*H)
                        , axis=1) / np.sum(np.exp(-beta*H), axis=1)
                    )
            
            dM0 = alpha*beta*M * \
                np.mean(
                    y1 * (np.sum(H1*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1)) +\
                    y2 * (np.sum(H2*np.exp(-beta*H), axis=1) / np.sum(np.exp(-beta*H), axis=1))
                    )

            Q_hat += dQ0 / 4.0
            q_hat += dq0 / 4.0
            M_hat += dM0 / 4.0


    return Q_hat, q_hat, M_hat

def relax(m, delta, alpha, beta, dF, lambda_w, rou=0.01, sample_num=10000, seed=42, max_restart=50, verbose=False):
    np.random.seed(seed)

    v1 = np.random.randn(sample_num)
    u1 = np.random.randn(sample_num)
    v2 = np.random.randn(sample_num)
    u2 = np.random.randn(sample_num)

    restart_count = 0

    while True:  # 主循环，允许多次重启
        # ---------- 随机初始化 ----------
        M = np.random.rand()
        Q = np.random.rand()
        q = np.random.rand() 

        if verbose:
            print(f"\n[Restart #{restart_count}] 初始化: M={M:.3f}, Q={Q:.3f}, q={q:.3f}")

        iteration = 0
        converged = False

        while iteration < 50000:  # 设定最大迭代步
            iteration += 1

            try:
                # 调用你已有的函数
                Q_hat, q_hat, M_hat = update_qQM_hat(m, delta, alpha, beta, M, Q, q, dF, v1, u1, v2, u2)
                dq, dQ, dM = update_qQM(q_hat, Q_hat, M_hat, beta, lambda_w)

                # 检查数值稳定性
                if np.any(np.isnan([dq, dQ, dM, Q_hat, q_hat, M_hat])):
                    raise FloatingPointError("NaN detected")

                # 计算收敛误差
                Q_new = (1 - rou) * Q + rou * dQ
                q_new = (1 - rou) * q + rou * dq
                M_new = (1 - rou) * M + rou * dM

                Q_es = abs(Q - Q_new)
                q_es = abs(q - q_new)
                M_es = abs(M - M_new)

                if np.max([Q_es, q_es, M_es]) < 1e-6:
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

# 超参数设定
m = 1.0
delta = 1.0
alpha = 0.8
beta = 20.5
dF = 1.2
lambda_w = 0.001
rou = 0.01  # 弛豫参数

Q, q, M = relax(m, delta, alpha, beta, dF, lambda_w, rou, sample_num=100, seed=47, verbose=True)
