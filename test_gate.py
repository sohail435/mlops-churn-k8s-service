# test_gate.py
import subprocess
import json

def run_qa_gate():
    print("🛠️ Starting QA Gate: Building Docker Image...")
    
    # 1. Test image build step
    build_process = subprocess.run(
        ["docker", "build", "-t", "mlops-baseline:latest", "."],
        capture_output=True, text=True
    )
    
    if build_process.returncode != 0:
        print("❌ QA GATE FAILED: Docker build broke.")
        print(build_process.stderr)
        return False
    print("✅ Docker image built successfully.")

    # 2. Test inference step inside the container
    print("🧪 Running Inference Verification Test...")
    sample_payload = '{"age": 34, "plan": "premium"}'
    
    run_process = subprocess.run(
        ["docker", "run", "--rm", "mlops-baseline:latest", sample_payload],
        capture_output=True, text=True
    )
    
    try:
        output = json.loads(run_process.stdout.strip())
        if "churn_prediction" in output:
            print("🎉 QA GATE PASSED! Container output structure is verified:")
            print(json.dumps(output, indent=2))
            return True
        else:
            print("❌ QA GATE FAILED: Output key missing.")
            return False
    except Exception as e:
        print(f"❌ QA GATE FAILED: Container returned invalid format. Error: {e}")
        print(f"Raw Output: {run_process.stdout}")
        return False

if __name__ == "__main__":
    run_qa_gate()