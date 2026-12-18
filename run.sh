#!/bin/bash

# Smart Waste Management Pipeline - Master Run Script

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}======================================================${NC}"
echo -e "${BLUE}   Smart Waste Management Pipeline   ${NC}"
echo -e "${BLUE}======================================================${NC}"

# 1. Run Tests
echo -e "\n${GREEN}[1/3] Running Tests...${NC}"
python3 -m pytest tests/
if [ $? -ne 0 ]; then
    echo "Tests failed! Aborting."
    exit 1
fi
echo "Tests passed."

# 2. Run Pipeline
echo -e "\n${GREEN}[2/3] Running Optimization Pipeline...${NC}"
python3 src/main.py
if [ $? -ne 0 ]; then
    echo "Pipeline execution failed!"
    exit 1
fi

# 3. Generate Visualization
echo -e "\n${GREEN}[3/3] Generating Visualization Dashboard...${NC}"
python3 scripts/visualize.py --benchmark results/benchmark.json --output outputs/dashboard
if [ $? -ne 0 ]; then
    echo "Visualization failed!"
    exit 1
fi

echo -e "\n${BLUE}======================================================${NC}"
echo -e "${GREEN}All steps completed successfully!${NC}"
echo -e "Dashboard available at: ${BLUE}outputs/dashboard/index.html (actually images only currently)${NC}"
echo -e "${BLUE}======================================================${NC}"
