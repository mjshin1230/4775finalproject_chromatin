import numpy as np

class MultivariateBinaryHMM:
    def __init__(self, n_states=5, n_marks=3, random_state=42):
        self.K = n_states
        self.M = n_marks
        rng = np.random.default_rng(random_state)

        self.pi = rng.random(n_states)
        self.pi /= self.pi.sum()

        self.A = rng.random((n_states, n_states))
        self.A /= self.A.sum(axis=1, keepdims=True)

        self.p = rng.random((n_states, n_marks)) * 0.8 + 0.1

    def _emission_prob(self, x):
        return np.prod(self.p ** x * (1 - self.p) ** (1 - x), axis=1)

    def forward(self, obs):
        T = obs.shape[0]
        alpha = np.zeros((T, self.K))
        alpha[0] = self.pi * self._emission_prob(obs[0])
        scale = alpha[0].sum()
        alpha[0] /= scale
        scales = [scale]

        for t in range(1, T):
            alpha[t] = self._emission_prob(obs[t]) * (alpha[t-1] @ self.A)
            scale = alpha[t].sum()
            if scale > 0:
                alpha[t] /= scale
            scales.append(scale)
        return alpha, np.array(scales)

    def backward(self, obs, scales):
        T = obs.shape[0]
        beta = np.zeros((T, self.K))
        beta[-1] = 1.0 / scales[-1] if scales[-1] > 0 else 1.0

        for t in reversed(range(T-1)):
            beta[t] = self.A @ (self._emission_prob(obs[t+1]) * beta[t+1])
            beta[t] /= scales[t] if scales[t] > 0 else 1.0
        return beta

    def baum_welch(self, obs, max_iter=50, tol=1e-4):
        logliks = []
        for i in range(max_iter):
            alpha, scales = self.forward(obs)
            beta = self.backward(obs, scales)
            loglik = np.sum(np.log(scales + 1e-10))
            logliks.append(loglik)

            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-10

            xi = np.zeros((obs.shape[0]-1, self.K, self.K))
            for t in range(obs.shape[0]-1):
                emis = self._emission_prob(obs[t+1])
                xi[t] = alpha[t][:, None] * self.A * emis * beta[t+1]
                xi[t] /= xi[t].sum() + 1e-10

            self.pi = gamma[0]
            self.A = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
            for m in range(self.M):
                self.p[:, m] = (gamma * obs[:, m][:, None]).sum(axis=0) / gamma.sum(axis=0)

            if i > 0 and abs(logliks[-1] - logliks[-2]) < tol:
                break
        return logliks

    def viterbi(self, obs):
        T = obs.shape[0]
        delta = np.zeros((T, self.K))
        psi = np.zeros((T, self.K), dtype=int)

        emis = self._emission_prob(obs[0])
        delta[0] = np.log(self.pi + 1e-10) + np.log(emis + 1e-10)

        for t in range(1, T):
            emis_t = np.log(self._emission_prob(obs[t]) + 1e-10)
            temp = delta[t-1][:, None] + np.log(self.A + 1e-10)
            delta[t] = np.max(temp, axis=0) + emis_t
            psi[t] = np.argmax(temp, axis=0)

        path = np.zeros(T, dtype=int)
        path[-1] = np.argmax(delta[-1])
        for t in reversed(range(T-1)):
            path[t] = psi[t+1][path[t+1]]
        return path