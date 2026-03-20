import requests
import time
import concurrent.futures
import statistics

API_URL = "http://localhost:8000/encode"

def send_request(session, text):
    start = time.time()
    try:
        response = session.post(API_URL, json={"text": text}, timeout=2)
        latency = time.time() - start
        return response.status_code, latency
    except Exception as e:
        return 500, time.time() - start

def stress_test_api(num_requests=200, concurrency=20):
    print(f"--- FastAPI Stress Test: {num_requests} requests, {concurrency} concurrency ---")
    texts = ["NVIDIA Elite Tokenizer stress test payload. " * 10 for _ in range(num_requests)]
    
    latencies = []
    status_codes = []
    
    with requests.Session() as session:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(send_request, session, text) for text in texts]
            for future in concurrent.futures.as_completed(futures):
                status, latency = future.result()
                status_codes.append(status)
                latencies.append(latency)
                
    success_rate = status_codes.count(200) / len(status_codes) * 100
    avg_latency = statistics.mean(latencies) * 1000
    p99_latency = statistics.quantiles(latencies, n=100)[98] * 1000
    
    print(f"Success Rate: {success_rate:.1f}%")
    print(f"Avg Latency:  {avg_latency:.2f}ms")
    print(f"P99 Latency:  {p99_latency:.2f}ms")
    
    if success_rate < 100:
        print("WARNING: API dropped requests under load!")
    if p99_latency > 50:
        print("WARNING: P99 latency exceeded 50ms target for elite infrastructure.")

if __name__ == "__main__":
    # Note: Requires the FastAPI server to be running (e.g., via docker-compose or uvicorn)
    try:
        stress_test_api()
    except Exception as e:
        print(f"API Stress Test FAILED: {str(e)}")
        print("Ensure the FastAPI server is running at http://localhost:8000")
