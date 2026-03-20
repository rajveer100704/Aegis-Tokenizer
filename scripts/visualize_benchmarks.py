import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    csv_file = "benchmark_results.csv"
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found. Please run scripts/comprehensive_benchmark.py first.")
        return

    # Load results
    df = pd.read_csv(csv_file)
    
    # Clean data (remove formatting for plotting)
    df['Throughput_Numeric'] = df['Throughput (tok/sec)'].str.replace(',', '').astype(float)
    df['Latency_Numeric'] = df['Avg Latency (ms/doc)'].astype(float)

    # 1. Throughput Comparison Plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(df['Tokenizer'], df['Throughput_Numeric'], color=['#4285F4', '#EA4335', '#FBBC05'])
    plt.title('Tokenizer Throughput Comparison (Higher is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('Tokens per Second', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add value labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:,.0f}', va='bottom', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('throughput_comparison.png', dpi=300)
    print("Saved throughput_comparison.png")

    # 2. Latency Comparison Plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(df['Tokenizer'], df['Latency_Numeric'], color=['#34A853', '#EA4335', '#FBBC05'])
    plt.title('Tokenizer Latency Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    plt.ylabel('Average Latency (ms/doc)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Add value labels
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.4f}', va='bottom', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('latency_comparison.png', dpi=300)
    print("Saved latency_comparison.png")

if __name__ == "__main__":
    main()
