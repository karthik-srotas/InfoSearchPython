import asyncio
from app.cosmos_service import cosmos_service
from app.elastic_service import elastic_service

async def sync_patient_details():
    print("--- Syncing patient-details to Elasticsearch ---")
    
    # 1. Define Index Mapping
    index_name = "patient-details"
    
    # Create mapping for patient-details index
    mapping = {
        "properties": {
            "patientId": {"type": "keyword"},
            "name": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
            "email": {"type": "keyword"},
            "phone": {"type": "keyword"},
            "countryCode": {"type": "keyword"},
            "consent": {"type": "boolean"},
            "currentStatus": {"type": "keyword"},
            "status": {"type": "keyword"},
            "source": {"type": "keyword"},
            "createdAt": {"type": "date"},
            "updatedAt": {"type": "date"}
        },
        # Enable dynamic mapping for any other fields (at root level, not in properties)
        "dynamic": True
    }
    
    # 2. Create/Recreate Index
    if not elastic_service.client:
        print("Elasticsearch client not initialized!")
        return
    
    if not elastic_service.create_index(index_name, mapping):
        print("Failed to create index. Aborting.")
        return
    
    # 3. Fetch from CosmosDB
    print("Fetching patient-details from CosmosDB...")
    try:
        query = "SELECT * FROM c"
        documents = cosmos_service.execute_query("patient-details", query)
        print(f"Found {len(documents)} patient detail records")
    except Exception as e:
        print(f"Error fetching from CosmosDB: {e}")
        return
    
    # 4. Index to Elasticsearch
    print("Indexing to Elasticsearch...")
    success_count = 0
    
    for doc in documents:
        try:
            doc_id = doc.get('id')
            clean_doc = {k: v for k, v in doc.items() if not k.startswith('_')}
            elastic_service.client.index(index=index_name, id=doc_id, document=clean_doc)
            success_count += 1
            
            if success_count % 100 == 0:
                print(f"Indexed {success_count} documents...")
        except Exception as e:
            print(f"Failed to index {doc.get('id')}: {e}")
    
    print(f"\n✅ Successfully indexed {success_count}/{len(documents)} patient details")

if __name__ == "__main__":
    asyncio.run(sync_patient_details())
