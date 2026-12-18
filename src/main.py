import sys
import os

# 1. Add the PROJECT ROOT to Python path so it finds 'src'
current_dir = os.path.dirname(os.path.abspath(__file__)) # src/
project_root = os.path.dirname(current_dir) # SmartWasteManagement/
sys.path.append(project_root)

import logging
from src.pipeline.orchestrator import PipelineOrchestrator

logging.basicConfig(level=logging.INFO, format='%(message)s')

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║  🚛 SMART WASTE MANAGEMENT - HYBRID OPTIMIZATION ENGINE      ║
    ║                                                              ║
    ║  PPO (Fast AI) → Selects WHICH bins to collect              ║
    ║  GA (Optimizer) → Finds SHORTEST route for those bins       ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    try:
        orchestrator = PipelineOrchestrator()
        
        # Run HYBRID mode (PPO selector + GA router)
        result = orchestrator.run_hybrid(max_bins=100)
        
        if result:
            print(f"""
    ┌─────────────────────────────────────┐
    │           SUMMARY                   │
    ├─────────────────────────────────────┤
    │  Bins Considered: {result['bins_considered']:>5}             │
    │  Bins Selected:   {result['bins_selected']:>5}             │
    │  PPO Time:        {result['ppo_time']:>5.2f}s            │
    │  Total Time:      {result['total_time']:>5.2f}s            │
    └─────────────────────────────────────┘
            """)
        
    except KeyboardInterrupt:
        print("\n⚠️ Pipeline stopped by user.")
    except Exception as e:
        print(f"\n❌ Critical Error: {e}")
        import traceback
        traceback.print_exc()