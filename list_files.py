import os
path = r'd:\Project\AI\ZeroToTransformer'
for f in os.listdir(path):
    if f.endswith('.py'):
        print(f)