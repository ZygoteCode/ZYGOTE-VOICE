import sys
sys.path.insert(0, "ML")
from zvista import data
if __name__ == "__main__":
    data.refresh("quick_train", 45)
    data.refresh("quick_test")
