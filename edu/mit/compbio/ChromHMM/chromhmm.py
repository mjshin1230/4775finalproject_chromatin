"""
ChromHMM Style HMM: Class + Random Initialization

The class includes:
- Number of states (K)
- Number of datasets (M)
- Initial state probabilities: randomly initialized
- Transition probs (parameter matrix 1)
- Emission probs (parameter matrix 2)
"""

import numpy as np

class ChromHMM:
    def __init__(self, n_states, n_marks, seed=0):
        np.random.seed(seed)
        self.K = n_states # by adding self. , we prevent the variables from perishing after exiting the init function. 
        self.M = n_marks

        # Initial probs are randomly initialized.
        self.pi = np.random.rand(self.K)
        self.pi /= self.pi.sum()

        # Transition matrix A: random, each row normalized
        self.A = np.random.rand(self.K, self.K)
        self.A /= self.A.sum(axis=1, keepdims=True)

        # Emission matrix: K x M, Bernoulli prob
        # For each state and each mark, p(X=1 | state=k)
        self.E = np.random.rand(self.K, self.M)

        # For forward/backward scaling
        self.tiny = 1e-12 # Very small constant to prevent underflow
        
    def forward(self, X):
        """
        X: N x M binary matrix (0/1), output of your Preprocessor. 
        Returns:
        alpha: N x K scaled forward matrix
        scales: length-N scaling factors

        The whole forward recursion formula:
        α(0) = π * emission_prob(x₀ | k)
        α(t) = emission_prob(xₜ | k) × ∑ₖ α(t−1, k′) A[k′→k]
        """
        N = X.shape[0]
        K = self.K

        alpha = np.zeros((N,K)) 
        scales = np.zeros(N)

        # At each time step t, forward probabilities are scaled:
        ## Why is scaling needed? Because forward prob becomes exponentially
        ## smaller at each time step. This is called underflow.
        ## We should constantly scale the probabilities, 
        ## bc each time step multiplies alpha, everything already becomes zero at the end.
        ## Scaling still does not change the true forward prob or the model's likelihood.


        # t=0 Initialization
        emis = self.emission_prob(X[0])
        alpha[0] = self.pi * emis
        scales[0] = alpha[0].sum() + self.tiny
        alpha[0] /= scales[0] # scaling alpha by dividing alpha by scaling factor in 'scales'. As divided by the same constant, ratio is maintained. 

        # t=1...N-1 recursion
        for t in range(1,N):
            emis = self._emission_prob(X[t])

            # alpha[t][k] = emis[k]* Σ_i (α[t−1][i] A[i][k])
            alpha[t] = emis*(alpha[t-1] @ self.A)
            scales[t] = alpha[t].sum() + self.tiny
            alpha[t] /= scales[t]

        return alpha, scales
    
    def backward(self, X, scales):
        N = X.shape[0]
        K = self.K

        beta = np.zeros((N,K))
        beta[N-1] = 1.0/scales[N-1]

        for t in range(N-2,-1,-1):
            emis = self._emission_prob(X[t+1])

            # β[t][k] = Σ_j A[k][j] * emis[j] * β[t+1][j]
            beta[t] = (self.A * emis) @ beta[t+1]

            beta[t] /= scales[t]  # scale to match forward pass

        return beta
    
    def _emission_prob(self,x):
        """
        x: length-M vector, 0/1
        ## Note that M is the number of datasets. 
        EX: x = [x1, x2, x3] = [H3K4me1, H3K4me2, H3K4me3] when M=3
        returns length-K vector
        The observed values from M different dataset for each state 
        is combined (multiplied) to compute one probability for each state. 
        """
        p = self.E

        prob = np.prod((p**x) * (1-p)**(1-x), axis=1) 
        # 1-x is because it is of Bernoulli distrb
        # p**x produces K different rows (one row per state)

        return prob + self.tiny
    
    # E and M steps
    def estep(self, X, alpha, beta):
        """
        E step uses the current guess of model parameters to infer hidden state info.
        Does not change the parameters but only answers:
        "Given my current model, what does the model think the hidden states probably are?"
        
        Gamma(t,k): Posterior (given all observations) probability of state k at time t
        A time point t is chosen (ex: t=57) => a vector with prob distribution over K states is returned. 

        xi(t, i, j): Transition probs
        = P(zt=i,, zt+1=j | X1:N)
        """
        N = X.shape[0]
        K = self.K

        # Posterior for each state
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)

        # Expected transitions
        xi = np.zeros((N-1, K, K))
        for t in range(N-1):
            emis = self._emission_prob(X[t+1])
            xi[t] = alpha[t][:,None] * self.A * emis[None,:] * beta[t+1]
            xi[t] /= xi[t].sum() + self.tiny

        return gamma, xi
    
    def mstep(self, X, gamma, xi):
        """
        Updates the model parameters (pi, A, and E) using posteror
        expectations (gamma and xi) from the E step. 
        """
        # Update pi
        self.pi = gamma[0]
        self.pi /= self.pi.sum()

        # Update A
        A_new = xi.sum(axis=0)
        A_new /= A_new.sum(axis=1, keepdims=True)
        self.A = A_new

        # Update E
        gamma_sum = gamma.sum(axis=0)[:, None]
        self.E = (gamma.T @ X) / (gamma_sum + self.tiny)

    def log_likelihood(self, scales):
        """
        Presents the log scaling factor that ChromHMM uses
        """
        return np.sum(np.log(scales+self.tiny))

    def fit(self, X, max_iter=20, tol=1e-4):
        """
        Trains HMM using defined functions of Baum-Welch EM algorithm.
        """
        # Initialize previous log-likelihood
        last_ll = None

        # Loop over EM iterations
        for it in range(max_iter):
            # Forward pass (scaled)
            alpha, scales = self.forward(X)
            # Backward pass (scaled)
            beta = self.backward(X, scales)
            # Expectation step (E-step) - computing expected hidden variables
            gamma, xi = self.estep(X, alpha, beta)
            # M step (Updating parameters to maximize likelihood)
            self.mstep(X, gamma, xi)

            ll = self.log_likelihood(scales)

            print(f"Iteration {it+1}, log-likelihood = {ll:4f}")

            # Consider the case of convergence: If the increase in log-likelihood
            # from last iteration is very small, model has converged and stops early. 
            if last_ll is not None and abs(ll - last_ll) < tol:
                print("Converged.")
                break

            # Store the updated log-likelihood for next iteration
            last_ll = ll