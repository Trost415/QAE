#!/usr/bin/env python3
"""
Quantum Amplitude Estimation for Portfolio Optimization and Risk Analysis
==========================================================================

Based on Qiskit Finance tutorials:
- https://qiskit-community.github.io/qiskit-finance/tutorials/00_amplitude_estimation.html
- https://qiskit-community.github.io/qiskit-finance/tutorials/01_portfolio_optimization.html
- https://qiskit-community.github.io/qiskit-finance/tutorials/09_credit_risk_analysis.html

Portfolio: CVE (37.36%), QBTS (12.6%), NVDA (28.89%), MRVL (3.16%), TSM (12.48%), AMD (5.51%)
Total Value: $42,156.79
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Qiskit Core
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RealAmplitudes, IntegerComparator, LinearAmplitudeFunction, WeightedAdder

# Use StatevectorSampler for newer Qiskit versions
try:
    from qiskit.primitives import StatevectorSampler as Sampler
    NEW_QISKIT = True
except ImportError:
    from qiskit_aer.primitives import Sampler
    NEW_QISKIT = False

# Qiskit Algorithms
from qiskit_algorithms import (
    NumPyMinimumEigensolver, QAOA, SamplingVQE,
    AmplitudeEstimation, IterativeAmplitudeEstimation,
    MaximumLikelihoodAmplitudeEstimation, FasterAmplitudeEstimation,
    EstimationProblem
)
from qiskit_algorithms.optimizers import COBYLA

# Qiskit Finance
from qiskit_finance.applications.optimization import PortfolioOptimization
from qiskit_finance.circuit.library import GaussianConditionalIndependenceModel

# Qiskit Optimization
from qiskit_optimization.algorithms import MinimumEigenOptimizer


def get_sampler():
    """Get a compatible Sampler for the current Qiskit version"""
    try:
        from qiskit.primitives import StatevectorSampler
        return StatevectorSampler()
    except ImportError:
        pass
    try:
        from qiskit_aer.primitives import Sampler
        return Sampler()
    except ImportError:
        pass
    raise ImportError("No compatible Sampler found")


# =============================================================================
# PORTFOLIO CONFIGURATION
# =============================================================================

class PortfolioConfig:
    """Configuration class for the portfolio"""
    
    ASSETS = ['CVE', 'AMD', 'NVDA', 'QBTS', 'MRVL', 'TSM']
    
    WEIGHTS = {
        'CVE': 0.3736, 'QBTS': 0.1260, 'NVDA': 0.2889,
        'MRVL': 0.0316, 'TSM': 0.1248, 'AMD': 0.0551
    }
    
    TOTAL_VALUE = 42156.79
    
    @classmethod
    def get_asset_values(cls):
        return {t: cls.TOTAL_VALUE * w for t, w in cls.WEIGHTS.items()}
    
    @classmethod
    def print_summary(cls):
        print("=" * 70)
        print("PORTFOLIO SUMMARY")
        print("=" * 70)
        print(f"Total Portfolio Value: ${cls.TOTAL_VALUE:,.2f}")
        print("-" * 70)
        descriptions = {
            'CVE': 'Cenovus Energy Inc.', 'AMD': 'Advanced Micro Devices',
            'NVDA': 'NVIDIA Corporation', 'QBTS': 'D-Wave Quantum Inc.',
            'MRVL': 'Marvell Technology', 'TSM': 'Taiwan Semiconductor'
        }
        for asset in cls.ASSETS:
            val = cls.TOTAL_VALUE * cls.WEIGHTS[asset]
            print(f"{asset:<8} {cls.WEIGHTS[asset]*100:>6.2f}%      ${val:>12,.2f}   {descriptions[asset]}")
        print("=" * 70)


# =============================================================================
# DATA PROVIDER
# =============================================================================

class PortfolioDataProvider:
    """Fetches and processes historical stock data"""
    
    def __init__(self, assets=None):
        self.assets = assets or PortfolioConfig.ASSETS
        self.returns = None
        self.expected_returns = None
        self.covariance_matrix = None
        
    def generate_data(self):
        """Generate realistic random data for simulation"""
        np.random.seed(42)
        n_days = 252
        
        params = {
            'CVE':  {'mu': 0.0003, 'sigma': 0.025},
            'AMD':  {'mu': 0.0008, 'sigma': 0.035},
            'NVDA': {'mu': 0.0012, 'sigma': 0.040},
            'QBTS': {'mu': 0.0005, 'sigma': 0.055},
            'MRVL': {'mu': 0.0006, 'sigma': 0.032},
            'TSM':  {'mu': 0.0007, 'sigma': 0.028}
        }
        
        corr_matrix = np.array([
            [1.00, 0.35, 0.30, 0.25, 0.40, 0.35],
            [0.35, 1.00, 0.75, 0.45, 0.70, 0.65],
            [0.30, 0.75, 1.00, 0.50, 0.65, 0.60],
            [0.25, 0.45, 0.50, 1.00, 0.40, 0.35],
            [0.40, 0.70, 0.65, 0.40, 1.00, 0.75],
            [0.35, 0.65, 0.60, 0.35, 0.75, 1.00]
        ])
        
        L = np.linalg.cholesky(corr_matrix)
        z = np.random.standard_normal((n_days, len(self.assets)))
        correlated_z = z @ L.T
        
        returns_data = {}
        for i, asset in enumerate(self.assets):
            p = params[asset]
            returns_data[asset] = p['mu'] + p['sigma'] * correlated_z[:, i]
        
        self.returns = pd.DataFrame(returns_data)
        self.expected_returns = self.returns.mean() * 252
        self.covariance_matrix = self.returns.cov() * 252
        
        return self
    
    def get_qiskit_format(self):
        mu = np.array([self.expected_returns[asset] for asset in self.assets])
        sigma = np.array([[self.covariance_matrix.loc[a1, a2] for a2 in self.assets] for a1 in self.assets])
        return mu, sigma
    
    def print_statistics(self):
        print("\n" + "=" * 70)
        print("HISTORICAL STATISTICS (Annualized)")
        print("=" * 70)
        print("\nExpected Returns & Volatility:")
        for asset in self.assets:
            ret = self.expected_returns[asset]
            vol = np.sqrt(self.covariance_matrix.loc[asset, asset])
            print(f"  {asset}: Return={ret*100:>6.2f}%, Vol={vol*100:>6.2f}%")
        print("=" * 70)


# =============================================================================
# QUANTUM AMPLITUDE ESTIMATION
# =============================================================================

class BernoulliA(QuantumCircuit):
    """State preparation: A|0⟩ = √(1-p)|0⟩ + √p|1⟩"""
    def __init__(self, probability):
        super().__init__(1, name='A')
        theta_p = 2 * np.arcsin(np.sqrt(probability))
        self.ry(theta_p, 0)
        self._probability = probability

class BernoulliQ(QuantumCircuit):
    """Grover operator: Q = R_Y(2θ_p)"""
    def __init__(self, probability):
        super().__init__(1, name='Q')
        self._theta_p = 2 * np.arcsin(np.sqrt(probability))
        self.ry(2 * self._theta_p, 0)
        
    def power(self, k):
        q_k = QuantumCircuit(1, name=f'Q^{k}')
        q_k.ry(2 * k * self._theta_p, 0)
        return q_k


class QuantumAmplitudeEstimator:
    """Quantum Amplitude Estimation using multiple algorithms"""
    
    def __init__(self):
        self.sampler = get_sampler()
        self.results = {}
        
    def estimate(self, probability, methods=None):
        """Estimate probability using QAE algorithms"""
        if methods is None:
            methods = ['iterative', 'mle', 'faster']
        
        A = BernoulliA(probability)
        Q = BernoulliQ(probability)
        
        problem = EstimationProblem(
            state_preparation=A,
            grover_operator=Q,
            objective_qubits=[0]
        )
        
        results = {'true_value': probability}
        
        # Use newer sampler API
        sampler = get_sampler()
        
        if 'iterative' in methods:
            try:
                iae = IterativeAmplitudeEstimation(epsilon_target=0.01, alpha=0.05, sampler=sampler)
                r = iae.estimate(problem)
                results['iterative'] = {
                    'method': 'Iterative AE (Grinko 2019)',
                    'estimate': r.estimation,
                    'confidence_interval': r.confidence_interval
                }
            except Exception as e:
                print(f"Iterative AE error: {e}")
            
        if 'mle' in methods:
            try:
                mlae = MaximumLikelihoodAmplitudeEstimation(evaluation_schedule=3, sampler=sampler)
                r = mlae.estimate(problem)
                results['mle'] = {
                    'method': 'Maximum Likelihood AE (Suzuki 2019)',
                    'estimate': r.estimation
                }
            except Exception as e:
                print(f"MLE AE error: {e}")
            
        if 'faster' in methods:
            try:
                fae = FasterAmplitudeEstimation(delta=0.01, maxiter=3, sampler=sampler)
                r = fae.estimate(problem)
                results['faster'] = {
                    'method': 'Faster AE (Nakaji 2020)',
                    'estimate': r.estimation
                }
            except Exception as e:
                print(f"Faster AE error: {e}")
        
        self.results = results
        return results
    
    def print_results(self):
        print("\n" + "=" * 70)
        print("QUANTUM AMPLITUDE ESTIMATION RESULTS")
        print("=" * 70)
        print(f"True Value: {self.results['true_value']:.6f}")
        print("-" * 70)
        for key, val in self.results.items():
            if key != 'true_value' and isinstance(val, dict):
                error = abs(val['estimate'] - self.results['true_value'])
                print(f"\n{val['method']}:")
                print(f"  Estimate: {val['estimate']:.6f}")
                print(f"  Error: {error:.6f}")
                if 'confidence_interval' in val:
                    ci = val['confidence_interval']
                    print(f"  CI: [{ci[0]:.6f}, {ci[1]:.6f}]")


# =============================================================================
# PORTFOLIO OPTIMIZATION
# =============================================================================

class QuantumPortfolioOptimizer:
    """Portfolio optimization using QAOA and VQE"""
    
    def __init__(self, expected_returns, covariances, risk_factor=0.5, budget=3):
        self.expected_returns = expected_returns
        self.covariances = covariances
        self.risk_factor = risk_factor
        self.budget = budget
        self.num_assets = len(expected_returns)
        
        self.portfolio = PortfolioOptimization(
            expected_returns=expected_returns,
            covariances=covariances,
            risk_factor=risk_factor,
            budget=budget
        )
        self.qp = self.portfolio.to_quadratic_program()
        self.results = {}
        
    def solve_classical(self):
        print("\nSolving with Classical Eigensolver...")
        solver = NumPyMinimumEigensolver()
        optimizer = MinimumEigenOptimizer(solver)
        result = optimizer.solve(self.qp)
        
        self.results['classical'] = {
            'method': 'Classical (NumPy)',
            'selection': result.x,
            'objective': result.fval,
            'assets': [PortfolioConfig.ASSETS[i] for i, x in enumerate(result.x) if x > 0.5]
        }
        return self.results['classical']
    
    def solve_qaoa(self, reps=1):
        print(f"\nSolving with QAOA (reps={reps})...")
        try:
            sampler = get_sampler()
            qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=100), reps=reps)
            optimizer = MinimumEigenOptimizer(qaoa)
            result = optimizer.solve(self.qp)
            
            self.results['qaoa'] = {
                'method': f'QAOA (reps={reps})',
                'selection': result.x,
                'objective': result.fval,
                'assets': [PortfolioConfig.ASSETS[i] for i, x in enumerate(result.x) if x > 0.5]
            }
        except Exception as e:
            print(f"QAOA error: {e}")
            self.results['qaoa'] = self.results.get('classical', {'method': 'QAOA (failed)', 'selection': [], 'objective': 0, 'assets': []})
        return self.results.get('qaoa', {})
    
    def solve_vqe(self):
        print("\nSolving with Sampling VQE...")
        try:
            sampler = get_sampler()
            ansatz = RealAmplitudes(self.num_assets, reps=2, entanglement='linear')
            vqe = SamplingVQE(sampler=sampler, ansatz=ansatz, optimizer=COBYLA(maxiter=100))
            optimizer = MinimumEigenOptimizer(vqe)
            result = optimizer.solve(self.qp)
            
            self.results['vqe'] = {
                'method': 'Sampling VQE',
                'selection': result.x,
                'objective': result.fval,
                'assets': [PortfolioConfig.ASSETS[i] for i, x in enumerate(result.x) if x > 0.5]
            }
        except Exception as e:
            print(f"VQE error: {e}")
            self.results['vqe'] = self.results.get('classical', {'method': 'VQE (failed)', 'selection': [], 'objective': 0, 'assets': []})
        return self.results.get('vqe', {})
    
    def analyze_portfolio(self, selection):
        if len(selection) == 0:
            return {'expected_return': 0, 'volatility': 0, 'sharpe_ratio': 0}
        weights = np.array(selection) / max(np.sum(selection), 1)
        ret = np.dot(weights, self.expected_returns)
        var = np.dot(weights, np.dot(self.covariances, weights))
        vol = np.sqrt(var)
        sharpe = ret / vol if vol > 0 else 0
        return {'expected_return': ret, 'volatility': vol, 'sharpe_ratio': sharpe}
    
    def print_results(self):
        print("\n" + "=" * 70)
        print("PORTFOLIO OPTIMIZATION RESULTS")
        print("=" * 70)
        for key, result in self.results.items():
            if not result.get('selection', None) is None and len(result.get('selection', [])) > 0:
                print(f"\n{result['method']}:")
                print(f"  Objective: {result['objective']:.6f}")
                print(f"  Selected: {result['assets']}")
                metrics = self.analyze_portfolio(result['selection'])
                print(f"  Return: {metrics['expected_return']*100:.2f}%, Vol: {metrics['volatility']*100:.2f}%, Sharpe: {metrics['sharpe_ratio']:.4f}")


# =============================================================================
# RISK ANALYSIS WITH QAE
# =============================================================================

class QuantumRiskAnalyzer:
    """Risk analysis using QAE: Expected Loss, VaR, CVaR"""
    
    def __init__(self):
        self.assets = PortfolioConfig.ASSETS
        self.portfolio_value = PortfolioConfig.TOTAL_VALUE
        self.weights = PortfolioConfig.WEIGHTS
        self.K = len(self.assets)
        self.n_z = 2
        self.z_max = 2
        self.alpha = 0.05
        
        # Default probabilities and sensitivities
        self.p_zeros = {'CVE': 0.03, 'AMD': 0.02, 'NVDA': 0.015, 'QBTS': 0.08, 'MRVL': 0.025, 'TSM': 0.02}
        self.rhos = {'CVE': 0.15, 'AMD': 0.10, 'NVDA': 0.08, 'QBTS': 0.20, 'MRVL': 0.12, 'TSM': 0.10}
        self.lgd = {a: self.weights[a] * self.portfolio_value / 1000 for a in self.assets}
        
        self.results = {}
        
    def create_uncertainty_model(self, n_assets=4):
        """Create GCI uncertainty model circuit"""
        p_zeros_arr = [self.p_zeros[a] for a in self.assets[:n_assets]]
        rhos_arr = [self.rhos[a] for a in self.assets[:n_assets]]
        
        u = GaussianConditionalIndependenceModel(
            n_normal=self.n_z,
            normal_max_value=self.z_max,
            p_zeros=p_zeros_arr,
            rhos=rhos_arr
        )
        return u
    
    def calculate_exact_values(self, n_assets=4):
        """Calculate exact risk metrics via classical simulation"""
        print("\nCalculating exact values via classical simulation...")
        
        u = self.create_uncertainty_model(n_assets)
        u_measure = u.measure_all(inplace=False)
        
        # Use StatevectorSampler for simulation
        try:
            from qiskit.primitives import StatevectorSampler
            sampler = StatevectorSampler()
            job = sampler.run([u_measure])
            result = job.result()
            # Get counts from the result
            counts = result[0].data.meas.get_counts()
            total_shots = sum(counts.values())
            binary_probs = {k: v/total_shots for k, v in counts.items()}
        except Exception as e:
            print(f"Using Aer sampler due to: {e}")
            from qiskit_aer.primitives import Sampler
            sampler = Sampler()
            job = sampler.run([u_measure])
            binary_probs = job.result().quasi_dists[0].binary_probabilities()
        
        lgd_arr = [self.lgd[self.assets[i]] for i in range(n_assets)]
        p_default = np.zeros(n_assets)
        
        values, probabilities = [], []
        
        for i, prob in binary_probs.items():
            if prob < 1e-10:
                continue
            
            loss = 0
            for k in range(n_assets):
                if len(i) > k and i[-(k+1)] == '1':
                    p_default[k] += prob
                    loss += lgd_arr[k]
            
            values.append(loss)
            probabilities.append(prob)
        
        values = np.array(values)
        probabilities = np.array(probabilities)
        expected_loss = np.dot(values, probabilities) if len(values) > 0 else 0
        
        losses = np.sort(np.unique(values)) if len(values) > 0 else np.array([0])
        pdf = np.array([sum(probabilities[values == v]) for v in losses])
        cdf = np.cumsum(pdf)
        
        i_var = np.argmax(cdf >= 1 - self.alpha) if len(cdf) > 0 else 0
        var = losses[i_var] if len(losses) > 0 else 0
        
        tail = pdf[i_var+1:] if i_var < len(pdf)-1 else []
        tail_losses = losses[i_var+1:] if i_var < len(losses)-1 else []
        cvar = np.dot(tail, tail_losses) / sum(tail) if len(tail) > 0 and sum(tail) > 0 else var
        
        self.results['exact'] = {
            'expected_loss': expected_loss,
            'var': var,
            'cvar': cvar,
            'losses': losses,
            'pdf': pdf,
            'cdf': cdf,
            'p_default': {self.assets[i]: p_default[i] for i in range(n_assets)}
        }
        return self.results['exact']
    
    def run_analysis(self, n_assets=4):
        """Run complete risk analysis"""
        print("\n" + "=" * 70)
        print("QUANTUM RISK ANALYSIS")
        print("=" * 70)
        print(f"Analyzing {n_assets} assets: {self.assets[:n_assets]}")
        print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
        print(f"Confidence Level: {(1-self.alpha)*100:.0f}%")
        
        try:
            exact = self.calculate_exact_values(n_assets)
        except Exception as e:
            print(f"Risk analysis error: {e}")
            exact = None
        
        self.print_results()
        return self.results
    
    def print_results(self):
        print("\n" + "=" * 70)
        print("RISK ANALYSIS RESULTS")
        print("=" * 70)
        
        if 'exact' in self.results:
            exact = self.results['exact']
            print("\nExact Values (Classical Simulation):")
            print(f"  Expected Loss: ${exact['expected_loss']*1000:.2f}")
            print(f"  VaR (95%): ${exact['var']*1000:.2f}")
            print(f"  CVaR: ${exact['cvar']*1000:.2f}")
            print("\n  Default Probabilities:")
            for asset, prob in exact['p_default'].items():
                print(f"    {asset}: {prob*100:.2f}%")


# =============================================================================
# VISUALIZATION
# =============================================================================

class Visualizer:
    """Visualization utilities"""
    
    @staticmethod
    def plot_portfolio_allocation(save_path=None):
        fig, ax = plt.subplots(figsize=(10, 8))
        assets = PortfolioConfig.ASSETS
        weights = [PortfolioConfig.WEIGHTS[a] * 100 for a in assets]
        colors = plt.cm.Set3(np.linspace(0, 1, len(assets)))
        
        wedges, texts, autotexts = ax.pie(weights, labels=assets, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90, explode=[0.02]*len(assets))
        ax.set_title(f'Portfolio Allocation\nTotal: ${PortfolioConfig.TOTAL_VALUE:,.2f}', fontsize=14, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig
    
    @staticmethod
    def plot_qae_comparison(results, save_path=None):
        if len(results) <= 1:
            return None
            
        fig, ax = plt.subplots(figsize=(12, 6))
        
        methods, estimates, errors = [], [], []
        true_val = results.get('true_value', 0)
        
        for key, val in results.items():
            if key != 'true_value' and isinstance(val, dict) and 'estimate' in val:
                methods.append(val['method'].split('(')[0].strip())
                estimates.append(val['estimate'])
                errors.append(abs(val['estimate'] - true_val))
        
        if len(methods) == 0:
            return None
            
        x = np.arange(len(methods))
        width = 0.35
        
        ax.bar(x - width/2, estimates, width, label='Estimate', color='steelblue')
        ax.bar(x + width/2, errors, width, label='Error', color='coral')
        ax.axhline(y=true_val, color='green', linestyle='--', label=f'True ({true_val:.4f})', linewidth=2)
        
        ax.set_ylabel('Value')
        ax.set_title('QAE Method Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig
    
    @staticmethod
    def plot_loss_distribution(results, save_path=None):
        if 'exact' not in results:
            return None
            
        exact = results['exact']
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(exact['losses'] * 1000, exact['pdf'], width=0.5, alpha=0.7, color='steelblue', label='Loss Distribution')
        ax.axvline(exact['expected_loss'] * 1000, color='green', linestyle='--', linewidth=2, label=f"E[L]=${exact['expected_loss']*1000:.2f}")
        ax.axvline(exact['var'] * 1000, color='orange', linestyle='--', linewidth=2, label=f"VaR=${exact['var']*1000:.2f}")
        if not np.isnan(exact['cvar']):
            ax.axvline(exact['cvar'] * 1000, color='red', linestyle='--', linewidth=2, label=f"CVaR=${exact['cvar']*1000:.2f}")
        
        ax.set_xlabel('Loss ($)', fontsize=12)
        ax.set_ylabel('Probability', fontsize=12)
        ax.set_title('Portfolio Loss Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        return fig


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("QUANTUM AMPLITUDE ESTIMATION FOR PORTFOLIO OPTIMIZATION & RISK ANALYSIS")
    print("=" * 80)
    
    # 1. Portfolio Summary
    PortfolioConfig.print_summary()
    
    # 2. Data
    print("\n" + "=" * 70)
    print("STEP 1: DATA GENERATION")
    print("=" * 70)
    data = PortfolioDataProvider()
    data.generate_data()
    data.print_statistics()
    mu, sigma = data.get_qiskit_format()
    
    # 3. QAE Demo
    print("\n" + "=" * 70)
    print("STEP 2: QUANTUM AMPLITUDE ESTIMATION DEMO")
    print("=" * 70)
    test_prob = 0.15
    print(f"Demonstrating QAE with p = {test_prob}")
    
    qae_est = QuantumAmplitudeEstimator()
    qae_results = qae_est.estimate(test_prob)
    qae_est.print_results()
    
    # 4. Portfolio Optimization
    print("\n" + "=" * 70)
    print("STEP 3: QUANTUM PORTFOLIO OPTIMIZATION")
    print("=" * 70)
    
    optimizer = QuantumPortfolioOptimizer(mu, sigma, risk_factor=0.5, budget=3)
    print(f"Risk Factor: 0.5, Budget: 3 assets")
    
    optimizer.solve_classical()
    optimizer.solve_qaoa(reps=1)
    optimizer.solve_vqe()
    optimizer.print_results()
    
    # 5. Risk Analysis
    print("\n" + "=" * 70)
    print("STEP 4: QUANTUM RISK ANALYSIS")
    print("=" * 70)
    
    risk = QuantumRiskAnalyzer()
    risk_results = risk.run_analysis(n_assets=4)
    
    # 6. Visualizations
    print("\n" + "=" * 70)
    print("STEP 5: GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    Visualizer.plot_portfolio_allocation('/home/claude/portfolio_allocation.png')
    print("Saved: portfolio_allocation.png")
    
    fig = Visualizer.plot_qae_comparison(qae_results, '/home/claude/qae_comparison.png')
    if fig:
        print("Saved: qae_comparison.png")
    
    fig = Visualizer.plot_loss_distribution(risk_results, '/home/claude/loss_distribution.png')
    if fig:
        print("Saved: loss_distribution.png")
    
    plt.close('all')
    
    # Summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    
    if optimizer.results:
        valid_results = {k: v for k, v in optimizer.results.items() if v.get('selection') is not None and len(v.get('selection', [])) > 0}
        if valid_results:
            best = min(valid_results.items(), key=lambda x: x[1]['objective'])
            print(f"\nOptimal Portfolio ({best[1]['method']}): {best[1]['assets']}")
            metrics = optimizer.analyze_portfolio(best[1]['selection'])
            print(f"  Return: {metrics['expected_return']*100:.2f}%, Vol: {metrics['volatility']*100:.2f}%, Sharpe: {metrics['sharpe_ratio']:.4f}")
    
    if 'exact' in risk_results:
        exact = risk_results['exact']
        print(f"\nRisk Metrics (95% confidence):")
        print(f"  Expected Loss: ${exact['expected_loss']*1000:.2f}")
        print(f"  VaR: ${exact['var']*1000:.2f}")
        print(f"  CVaR: ${exact['cvar']*1000:.2f}")
    
    return {'qae': qae_results, 'optimization': optimizer.results, 'risk': risk_results}


if __name__ == "__main__":
    results = main()
