#!/usr/bin/env python3
"""
Check environment and run syncs with better error handling.
"""

import asyncio
import os
import sys
from dotenv import load_dotenv

load_dotenv()

from app.cosmos_service import cosmos_service
from app.elastic_service import elastic_service

async def main():
    print("="*80)
    print("SYNC ENVIRONMENT CHECK")
    print("="*80)
    
    # Check CosmosDB
    print("\n1. CosmosDB Status:")
    if cosmos_service.client and cosmos_service.database:
        print("   ✅ Connected")
        try:
            query = "SELECT TOP 1 * FROM c"
            docs = cosmos_service.execute_query("patient-details", query)
            print(f"   ✅ Can query: {len(docs)} sample document(s)")
        except Exception as e:
            print(f"   ❌ Query failed: {e}")
            return False
    else:
        print("   ❌ Not connected")
        return False
    
    # Check Elasticsearch
    print("\n2. Elasticsearch Status:")
    es_endpoint = os.getenv("ELASTICSEARCH_ENDPOINT")
    es_api_key = os.getenv("ELASTICSEARCH_API_KEY")
    
    if es_endpoint:
        print(f"   📍 Endpoint: {es_endpoint}")
        if es_api_key:
            print("   🔑 API Key: Configured")
        else:
            print("   🔑 API Key: Not configured (using local/no-auth)")
    else:
        print("   ⚠️  ELASTICSEARCH_ENDPOINT not set in .env")
        print("   💡 Set ELASTICSEARCH_ENDPOINT=http://localhost:9200 for local")
        print("   💡 Or set to your cloud Elasticsearch endpoint")
        return False
    
    if elastic_service.client:
        try:
            info = elastic_service.client.info()
            print(f"   ✅ Connected - Version: {info['version']['number']}")
        except Exception as e:
            print(f"   ❌ Connection failed: {e}")
            return False
    else:
        print("   ❌ Not connected")
        print("   💡 Please ensure Elasticsearch is running or endpoint is correct")
        return False
    
    print("\n" + "="*80)
    print("✅ All checks passed! Ready to sync.")
    print("="*80)
    
    # Ask user if they want to proceed
    print("\nProceed with sync? This will:")
    print("  1. Delete existing indices (if any)")
    print("  2. Create new indices with proper mappings")
    print("  3. Sync all data from CosmosDB")
    print("  4. Generate vector embeddings (this may take time)")
    
    response = input("\nContinue? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return False
    
    # Run syncs
    print("\n" + "="*80)
    print("STARTING SYNC")
    print("="*80)
    
    sync_scripts = [
        ("sync_patient_details.py", "Patient Details"),
        ("sync_cosmos_to_elastic.py", "Patient Snapshots"),
        ("sync_patient_medical_profile.py", "Patient Medical Profiles")
    ]
    
    import subprocess
    results = []
    
    for script, name in sync_scripts:
        print(f"\n{'='*80}")
        print(f"Syncing: {name}")
        print(f"{'='*80}")
        
        try:
            # Run script and show output in real-time
            process = subprocess.Popen(
                [sys.executable, script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Print output line by line
            for line in process.stdout:
                print(line.rstrip())
            
            process.wait()
            
            if process.returncode == 0:
                print(f"\n✅ {name} sync completed")
                results.append(True)
            else:
                print(f"\n❌ {name} sync failed (exit code: {process.returncode})")
                results.append(False)
                
        except Exception as e:
            print(f"\n❌ Error running {name} sync: {e}")
            results.append(False)
    
    # Verify
    print("\n" + "="*80)
    print("VERIFICATION")
    print("="*80)
    
    if not elastic_service.client:
        print("❌ Cannot verify - Elasticsearch not connected")
        return False
    
    indices = ["patient-details", "patient-snapshots", "patient-medical-profile"]
    all_good = True
    
    for idx in indices:
        try:
            exists = elastic_service.client.indices.exists(index=idx)
            if exists:
                count = elastic_service.client.count(index=idx)['count']
                print(f"✅ {idx}: {count} documents")
            else:
                print(f"❌ {idx}: does not exist")
                all_good = False
        except Exception as e:
            print(f"❌ {idx}: error - {e}")
            all_good = False
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    if all(results) and all_good:
        print("✅ All syncs completed successfully!")
        print("\nNext steps:")
        print("  1. Start API: python3 smart_search_api.py")
        print("  2. Test search: python3 test_search_complete.py")
        return True
    else:
        print("⚠️  Some syncs had issues. Please review output above.")
        return False

if __name__ == "__main__":
    try:
        success = asyncio.run(main())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

