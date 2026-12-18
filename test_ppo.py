import os
from src.algorithms.ppo import WasteCollectionEnv, PPOConfig, PPOAgent

# Define paths to your existing data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'chennai')
BIN_FILE = os.path.join(DATA_DIR, 'bin_locations_chennai.csv')
FILL_FILE = os.path.join(DATA_DIR, 'bin_fill_history_chennai.csv')

print(f"🧪 Testing with data from: {DATA_DIR}")

try:
    # Initialize Environment with YOUR files
    env = WasteCollectionEnv(
        bin_locations_file=BIN_FILE,
        fill_history_file=FILL_FILE,
        max_bins_per_episode=50
    )
    
    print("✅ Environment initialized successfully!")
    
    # Initialize Agent
    config = PPOConfig()
    agent = PPOAgent(config, env)
    
    # Test one step
    obs = env.reset()
    action = agent.predict(obs)
    next_obs, reward, done, info = env.step(action)
    
    print(f"✅ Step successful! Reward: {reward:.2f}")
    print("🎉 System is ready for training.")

except FileNotFoundError as e:
    print(f"❌ Data file missing: {e}")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()