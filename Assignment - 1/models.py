import numpy as np

def logsumexp(a, axis=None):
    """Numerically stable log sum exp to prevent underflow."""
    a_max = np.max(a, axis=axis, keepdims=True)
    if not np.isfinite(a_max).all():
        a_max = np.zeros_like(a_max)
    out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    out += a_max
    return np.squeeze(out, axis=axis) if axis is not None else out

class GMM:
    def __init__(self, n_components=5, max_iter=100, tol=1e-3):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None
        self.means = None
        self.vars = None 

    def _log_gaussian_pdf(self, X):
        n_samples, n_features = X.shape
        log_pdf = np.zeros((n_samples, self.n_components))
        
        for k in range(self.n_components):
            var = self.vars[k]
            mean = self.means[k]
            diff = X - mean
            log_prob = -0.5 * np.sum(np.log(2 * np.pi * var)) - 0.5 * np.sum((diff ** 2) / var, axis=1)
            log_pdf[:, k] = log_prob
            
        return log_pdf

    def _kmeans_init(self, X):
        """Runs a rigorous K-Means algorithm until convergence."""
        n_samples, n_features = X.shape
        np.random.seed(42)
    
        random_indices = np.random.choice(n_samples, self.n_components, replace=False)
        centroids = X[random_indices].copy()
        labels = np.zeros(n_samples)
        
        max_kmeans_iter = 300 
        
        for iteration in range(max_kmeans_iter):
            distances = np.zeros((n_samples, self.n_components))
            for k in range(self.n_components):
                distances[:, k] = np.sum((X - centroids[k]) ** 2, axis=1)
            
            new_labels = np.argmin(distances, axis=1)
            
            if np.array_equal(labels, new_labels):
                break
                
            labels = new_labels
            
            for k in range(self.n_components):
                cluster_points = X[labels == k]
                if len(cluster_points) > 0:
                    centroids[k] = np.mean(cluster_points, axis=0)
                else:
                
                    centroids[k] = X[np.random.choice(n_samples)]
                    
        return centroids, labels

    def fit(self, X):
        n_samples, n_features = X.shape
        
        centroids, labels = self._kmeans_init(X)
        
        self.means = centroids
        self.weights = np.zeros(self.n_components)
        self.vars = np.zeros((self.n_components, n_features))
        
        for k in range(self.n_components):
            cluster_data = X[labels == k]
            if len(cluster_data) > 1:
                self.weights[k] = len(cluster_data) / n_samples
                self.vars[k] = np.var(cluster_data, axis=0) + 1e-6
            else:
                self.weights[k] = 1e-6
                self.vars[k] = np.var(X, axis=0) + 1e-6
                
        self.weights /= np.sum(self.weights) 
        
        log_likelihood = -np.inf
        
        for _ in range(self.max_iter):
            # E-STEP
            log_pdf = self._log_gaussian_pdf(X)
            log_weights = np.log(self.weights + 1e-10) 
            
            weighted_log_prob = log_pdf + log_weights 
            
            log_prob_norm = logsumexp(weighted_log_prob, axis=1)
            log_resp = weighted_log_prob - log_prob_norm[:, np.newaxis]
            resp = np.exp(log_resp)
            
            # M-STEP
            Nk = np.sum(resp, axis=0)
            
            self.weights = Nk / n_samples
            self.means = np.dot(resp.T, X) / Nk[:, np.newaxis]
            
            for k in range(self.n_components):
                diff = X - self.means[k]
                self.vars[k] = np.dot(resp[:, k], diff ** 2) / Nk[k]
                self.vars[k] = np.maximum(self.vars[k], 1e-6) 
                
            # Convergence
            new_log_likelihood = np.sum(log_prob_norm)
            if np.abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            log_likelihood = new_log_likelihood

    def score(self, X):
        log_pdf = self._log_gaussian_pdf(X)
        weighted_log_prob = log_pdf + np.log(self.weights + 1e-10)
        return np.sum(logsumexp(weighted_log_prob, axis=1))

class DiscreteHMM:
    def __init__(self, n_states, n_observations, max_iter=100, tol=1e-6, random_state=None):
        self.n_states = n_states
        self.n_observations = n_observations  
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.pi = None  
        self.A = None   
        self.B = None   
        self.cluster_centers = None 

        self.log_likelihood_history = []

    def _fit_kmeans(self, X_list):
        if self.random_state is not None:
            np.random.seed(self.random_state)
            
        X_stacked = np.vstack(X_list)
        n_samples = X_stacked.shape[0]
        
        random_indices = np.random.choice(n_samples, self.n_observations, replace=False)
        self.cluster_centers = X_stacked[random_indices].copy()
        labels = np.zeros(n_samples)
        
        for _ in range(100):
            distances = np.zeros((n_samples, self.n_observations))
            for k in range(self.n_observations):
                distances[:, k] = np.sum((X_stacked - self.cluster_centers[k]) ** 2, axis=1)
                
            new_labels = np.argmin(distances, axis=1)
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            
            for k in range(self.n_observations):
                cluster_points = X_stacked[labels == k]
                if len(cluster_points) > 0:
                    self.cluster_centers[k] = np.mean(cluster_points, axis=0)
                else:
                    self.cluster_centers[k] = X_stacked[np.random.choice(n_samples)]

    def _discretize(self, X):
        distances = np.zeros((X.shape[0], self.n_observations))
        for k in range(self.n_observations):
            distances[:, k] = np.sum((X - self.cluster_centers[k]) ** 2, axis=1)
        return np.argmin(distances, axis=1)

    def _initialize_parameters(self, discrete_obs_list):
        """Implements Left-to-Right and Global Frequency initialization."""
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.pi = np.zeros(self.n_states)
        self.pi[0] = 1.0 

        self.A = np.zeros((self.n_states, self.n_states))
        for i in range(self.n_states):
            if i == self.n_states - 1:
                self.A[i, i] = 1.0  
            else:
                self.A[i, i] = 0.6      
                self.A[i, i + 1] = 0.4 

        all_symbols = np.concatenate(discrete_obs_list)
        global_counts = np.bincount(all_symbols, minlength=self.n_observations)
        global_freq = global_counts / (global_counts.sum() + 1e-12)
        
        random_matrix = np.random.rand(self.n_states, self.n_observations)
        random_matrix /= random_matrix.sum(axis=1, keepdims=True) 
        
        self.B = (0.5 * random_matrix) + (0.5 * global_freq)
        self.B /= self.B.sum(axis=1, keepdims=True) 

    def _forward(self, obs):
        T = len(obs)
        alpha = np.zeros((T, self.n_states))
        scale = np.zeros(T)

        alpha[0] = self.pi * self.B[:, obs[0]]
        scale[0] = alpha[0].sum() + 1e-12
        alpha[0] /= scale[0]

        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]
            scale[t] = alpha[t].sum() + 1e-12
            alpha[t] /= scale[t]

        log_likelihood = np.sum(np.log(scale))
        return alpha, scale, log_likelihood

    def _backward(self, obs, scale):
        T = len(obs)
        beta = np.zeros((T, self.n_states))
        beta[-1] = 1.0 / scale[-1]

        for t in reversed(range(T - 1)):
            beta[t] = self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])
            beta[t] /= scale[t]

        return beta

    def fit(self, X_list):
        self._fit_kmeans(X_list)
        discrete_obs_list = [self._discretize(X) for X in X_list]
        
        self._initialize_parameters(discrete_obs_list)
        prev_ll = None

        for _ in range(self.max_iter):
            total_log_likelihood = 0

            A_num = np.zeros((self.n_states, self.n_states))
            B_num = np.zeros((self.n_states, self.n_observations))

            for obs in discrete_obs_list:
                T = len(obs)
                alpha, scale, log_likelihood = self._forward(obs)
                beta = self._backward(obs, scale)
                total_log_likelihood += log_likelihood

                gamma = alpha * beta
                gamma /= (gamma.sum(axis=1, keepdims=True) + 1e-12)

                xi = np.zeros((T - 1, self.n_states, self.n_states))
                for t in range(T - 1):
                    denom = (alpha[t][:, None] * self.A * self.B[:, obs[t + 1]] * beta[t + 1]).sum()
                    xi[t] = (alpha[t][:, None] * self.A * self.B[:, obs[t + 1]] * beta[t + 1]) / (denom + 1e-12)

                A_num += xi.sum(axis=0)
                
                for k in range(self.n_states):
                    B_num[k, :] += np.bincount(obs, weights=gamma[:, k], minlength=self.n_observations)

            A_den = A_num.sum(axis=1, keepdims=True)
            A_den[A_den == 0] = 1.0 
            self.A = A_num / A_den
            
            B_den = B_num.sum(axis=1, keepdims=True)
            B_den[B_den == 0] = 1.0 
            self.B = B_num / B_den

            self.log_likelihood_history.append(total_log_likelihood)
            if prev_ll is not None and abs(total_log_likelihood - prev_ll) < self.tol:
                break
            prev_ll = total_log_likelihood

        return self

    def score(self, X):
        obs = self._discretize(X)
        _, _, log_likelihood = self._forward(obs)
        return log_likelihood
    


class ContinuousHMM:
    
    def __init__(self, n_states, max_iter=100, tol=1e-6, random_state=None):
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.pi = None  
        self.A = None   
        self.means = None 
        self.vars = None  

        self.log_likelihood_history = []
    
        self.lr_mask = np.eye(self.n_states) + np.diag(np.ones(self.n_states - 1), k=1)

    def _initialize_parameters(self, X_list):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        n_features = X_list[0].shape[1]

        self.pi = np.zeros(self.n_states)
        self.pi[0] = 1.0 

        self.A = np.zeros((self.n_states, self.n_states))
        for i in range(self.n_states):
            self.A[i, i] = 0.6 if i < self.n_states - 1 else 1.0
            if i < self.n_states - 1:
                self.A[i, i + 1] = 0.4  
        self.A *= self.lr_mask 

        X_stacked = np.vstack(X_list)
        n_samples = X_stacked.shape[0]
        
        random_indices = np.random.choice(n_samples, self.n_states, replace=False)
        centroids = X_stacked[random_indices].copy()
        labels = np.zeros(n_samples)
        
        for _ in range(100):
            distances = np.zeros((n_samples, self.n_states))
            for k in range(self.n_states):
                distances[:, k] = np.sum((X_stacked - centroids[k]) ** 2, axis=1)
            new_labels = np.argmin(distances, axis=1)
            if np.array_equal(labels, new_labels): break
            labels = new_labels
            for k in range(self.n_states):
                cluster_points = X_stacked[labels == k]
                centroids[k] = np.mean(cluster_points, axis=0) if len(cluster_points) > 0 else X_stacked[np.random.choice(n_samples)]

        self.means = np.zeros((self.n_states, n_features))
        self.vars = np.zeros((self.n_states, n_features))
        
        for k in range(self.n_states):
            cluster_points = X_stacked[labels == k]
            if len(cluster_points) > 1:
                self.means[k] = np.mean(cluster_points, axis=0)
                self.vars[k] = np.var(cluster_points, axis=0) + 1e-6
            else:
                self.means[k] = centroids[k]
                self.vars[k] = np.var(X_stacked, axis=0) + 1e-6

    def _compute_emission(self, obs):
       
        diff = obs[:, np.newaxis, :] - self.means[np.newaxis, :, :] 
        
        exponent = -0.5 * np.sum((diff ** 2) / self.vars[np.newaxis, :, :], axis=2)
        log_det = -0.5 * np.sum(np.log(2 * np.pi * self.vars), axis=1) 
        
        log_B = exponent + log_det

        B = np.exp(log_B)
        
        return B + 1e-100 

    def _forward(self, B):
        T = B.shape[0]
        alpha = np.zeros((T, self.n_states))
        scale = np.zeros(T)
        alpha[0] = self.pi * B[0, :]
        scale[0] = alpha[0].sum() + 1e-12
        alpha[0] /= scale[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * B[t, :]
            scale[t] = alpha[t].sum() + 1e-12
            alpha[t] /= scale[t]
        return alpha, scale, np.sum(np.log(scale))

    def _backward(self, B, scale):
        T = B.shape[0]
        beta = np.zeros((T, self.n_states))
        beta[-1] = 1.0 / scale[-1]
        for t in reversed(range(T - 1)):
            beta[t] = self.A @ (B[t + 1, :] * beta[t + 1])
            beta[t] /= scale[t]
        return beta

    def fit(self, X_list):
        self._initialize_parameters(X_list)
        n_features = X_list[0].shape[1]
        prev_ll = None

        for _ in range(self.max_iter):
            total_log_likelihood = 0
            
            A_num = np.zeros((self.n_states, self.n_states))
            gamma_sum = np.zeros(self.n_states)
            means_num = np.zeros((self.n_states, n_features))
            vars_num = np.zeros((self.n_states, n_features))

            for obs in X_list:
                T = len(obs)
                B = self._compute_emission(obs)
                
                alpha, scale, log_likelihood = self._forward(B)
                beta = self._backward(B, scale)
                total_log_likelihood += log_likelihood

                gamma = alpha * beta
                gamma /= (gamma.sum(axis=1, keepdims=True) + 1e-12)

                xi = np.zeros((T - 1, self.n_states, self.n_states))
                for t in range(T - 1):
                    denom = (alpha[t][:, None] * self.A * B[t + 1, :] * beta[t + 1]).sum()
                    xi[t] = (alpha[t][:, None] * self.A * B[t + 1, :] * beta[t + 1]) / (denom + 1e-12)

                A_num += xi.sum(axis=0)
                gamma_sum += gamma.sum(axis=0)
                for j in range(self.n_states):
                    means_num[j] += np.dot(gamma[:, j], obs)
                    diff = obs - self.means[j]
                    vars_num[j] += np.dot(gamma[:, j], diff ** 2)

            A_den = A_num.sum(axis=1, keepdims=True)
            A_den[A_den == 0] = 1.0 
            self.A = A_num / A_den
            
            self.A *= self.lr_mask
            A_row_sums = self.A.sum(axis=1, keepdims=True)
            A_row_sums[A_row_sums == 0] = 1.0 
            self.A /= A_row_sums
   
            self.means = means_num / (gamma_sum[:, np.newaxis] + 1e-12)
            self.vars = vars_num / (gamma_sum[:, np.newaxis] + 1e-12)
            self.vars = np.maximum(self.vars, 1e-6) 

            self.log_likelihood_history.append(total_log_likelihood)
            if prev_ll is not None and abs(total_log_likelihood - prev_ll) < self.tol:
                break
            prev_ll = total_log_likelihood

        return self

    def score(self, obs):
        B = self._compute_emission(obs)
        _, _, log_likelihood = self._forward(B)
        return log_likelihood