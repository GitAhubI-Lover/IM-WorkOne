import os
import torch
import torch.nn as nn
import numpy as np
from anthropic import Anthropic

#MY_API_KEY = " "

# 1. Task Definition
TASK_PROMPT = """
You are an ML Engineer. Implement a PyTorch module `LlamaSwiGLU`.
Formula: SwiGLU(x) = SiLU(xW + b) * (xV + c)

Requirements:
1. Module takes `dim` and `intermediate_dim` as input.
2. Optimization: Use a SINGLE `nn.Linear(dim, 2 * intermediate_dim)` to project input.
3. Split the linear output into two parts (gate and value) for the calculation.
4. Return the result.
Note: Pay attention to the output dimension of the linear layer; it must be exactly twice the intermediate dimension.
"""

# 2. Grader
def grade_task(code_str):
    """
    Validates the model's output based on correctness and engineering requirements.
    """
    try:
        # Dynamic execution of model-generated code
        namespace = {}
        exec(code_str, namespace)
        LlamaSwiGLU = namespace.get('LlamaSwiGLU')
        
        if not LlamaSwiGLU:
            return False, "Class LlamaSwiGLU not found."

        # Test Data
        batch_size, d_in, d_out = 4, 128, 256
        x = torch.randn(batch_size, d_in)
        model = LlamaSwiGLU(d_in, d_out)
        
        # Checkpoint 1: Structural Check (whether weight merging has been implemented)
        # It is expected that there is exactly one Linear layer, and the output dimension is 2 * d_out
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        if len(linears) != 1:
            return False, f"Expected 1 Linear layer (fused), found {len(linears)}."
        if linears[0].out_features != 2 * d_out:
            return False, f"Fused layer output should be {2 * d_out}."

        # Checkpoint 2: Numerical Precision
        with torch.no_grad():
            output = model(x)
            # Verify
            w_fused = linears[0].weight
            b_fused = linears[0].bias
            res_fused = torch.matmul(x, w_fused.t()) + b_fused
            gate, value = res_fused.chunk(2, dim=-1)
            expected = torch.nn.functional.silu(gate) * value
            
            torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)
            
        return True, "Passed all tests!"
    except Exception as e:
        return False, f"Error during grading: {str(e)}"

# 3. Main run part
def main():
    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    #client = Anthropic(api_key=MY_API_KEY)
    success_count = 0
    total_runs = 100 # run 100 to calcuate the success rate 

    print(f"Starting evaluation (Total runs: {total_runs})...,please wait and don't touch the keyboard")

    for i in range(total_runs):
        #wh,print(f"Run {i+1}/total_runs: ", end="")
        
        message = client.messages.create(
            #model="claude-3-5-sonnet-latest",
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            messages=[{"role": "user", "content": TASK_PROMPT}]
        )
        
        # get the code block
        raw_content = message.content[0].text
        code = raw_content.split("```python")[-1].split("```")[0].strip()
        
        success, reason = grade_task(code)
        if success:
            success_count += 1
            #wh,print("✅ Success")
        #else:
            #wh,print(f"❌ Failed ({reason})")
            #fail_count += 1

    pass_rate = (success_count / total_runs) * 100
    print("-" * 30)
    print(f"Final Pass Rate: {pass_rate}%")
    
    # Verify the requirement 10%-40%  
    if 10 <= pass_rate <= 40:
        print("Result: Goal achieved! The task difficulty is appropriate.")
    else:
        print(f"Result: Needs tuning. Target is 10-40%, current is {pass_rate}%.")

if __name__ == "__main__":
    main()