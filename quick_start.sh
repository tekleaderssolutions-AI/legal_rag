#!/bin/bash
# quick_start.sh — Fast setup script for Legal RAG system

set -e

echo "╔════════════════════════════════════════════════════╗"
echo "║   LEGAL RAG QUICK START                           ║"
echo "║   Production-Grade Statutory Retrieval Engine     ║"
echo "╚════════════════════════════════════════════════════╝"
echo ""

# Step 1: Install dependencies
echo "Step 1: Installing dependencies..."
pip install -q -r backend/requirements.txt
echo "✓ Dependencies installed"
echo ""

# Step 2: Validate system
echo "Step 2: Validating system..."
python validate_system.py
echo ""

# Step 3: Database setup (optional - requires PostgreSQL)
echo "Step 3: Database setup (Optional)"
echo "If PostgreSQL is running, this will initialize the database."
read -p "Initialize database? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/db_loader.py
    echo "✓ Database initialized"
else
    echo "⚠ Skipped database initialization"
fi
echo ""

# Step 4: Generate embeddings (optional)
echo "Step 4: Generate embeddings (Optional)"
echo "For testing, you can limit to 1000 chunks: --limit 1000"
read -p "Generate embeddings? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    read -p "Limit chunks (enter number or press Enter for all)? " limit_param
    if [ -z "$limit_param" ]; then
        python create_embeddings.py
    else
        python create_embeddings.py --limit $limit_param
    fi
    echo "✓ Embeddings generated"
else
    echo "⚠ Skipped embedding generation (system will run in BM25-only mode)"
fi
echo ""

# Step 5: Start API
echo "Step 5: Starting API..."
echo "API will be available at http://localhost:8000"
echo ""
echo "╔════════════════════════════════════════════════════╗"
echo "║   Starting FastAPI server...                       ║"
echo "║   Press Ctrl+C to stop                             ║"
echo "╚════════════════════════════════════════════════════╝"
echo ""

cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
