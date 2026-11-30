import os
import sys

# Permite `import albumes` al correr `pytest` desde la raiz del repo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
