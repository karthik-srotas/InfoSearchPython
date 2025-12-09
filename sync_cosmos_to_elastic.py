import asyncio
import os
from dotenv import load_dotenv
from app.cosmos_service import cosmos_service
from app.elastic_service import elastic_service

load_dotenv()

from app.llm_service import llm_service

async def sync_data():
    print("--- Starting Sync: Cosmos DB -> Elasticsearch ---")
    
    # 1. Define Index Mapping
    index_name = "patient-snapshots"
    vector_field_config = {
        "type": "dense_vector",
        "dims": 384,  # Dimensions for all-MiniLM-L6-v2
        "index": True,
        "similarity": "cosine"
    }
    
    mapping = {
        "properties": {
            "snapshot": {
                "properties": {
                    "outreachAISummary_vector": vector_field_config,
                    "teleScreeningAISummary_vector": vector_field_config,
                    "aiSummary": {
                        "properties": {
                            "latestUpdate_vector": vector_field_config,
                            "comprehensive_vector": vector_field_config
                        }
                    }
                }
            },
            "medicalProfile": {
                "properties": {
                    "conditions": {
                        "type": "nested",
                        "properties": {
                            "name_vector": vector_field_config,
                            "details_vector": vector_field_config
                        }
                    },
                    "medications": {
                        "type": "nested",
                        "properties": {
                            "name_vector": vector_field_config
                        }
                    },
                    "allergies": {
                        "type": "nested",
                        "properties": {
                            "substance_vector": vector_field_config,
                            "reaction_vector": vector_field_config
                        }
                    },
                    "familyHistory": {
                        "type": "nested",
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    },
                    "vaccinations": {
                        "type": "nested",
                        "properties": {
                            "name_vector": vector_field_config,
                            "description_vector": vector_field_config
                        }
                    }
                }
            }
        },
        # Enable dynamic mapping for all other fields (at root level)
        "dynamic": True
    }
    
    # 2. Recreate Index
    if not elastic_service.create_index(index_name, mapping):
        print("Failed to create index. Aborting.")
        return

    # 3. Fetch data from Cosmos DB
    print("Fetching data from Cosmos DB (patient-snapshots)...")
    try:
        query = "SELECT * FROM c"
        documents = cosmos_service.execute_query("patient-snapshots", query)
        print(f"Found {len(documents)} documents in Cosmos DB.")
    except Exception as e:
        print(f"Error fetching from Cosmos DB: {e}")
        return

    # 4. Index into Elasticsearch with Embeddings
    print("Generating embeddings and indexing...")
    success_count = 0
    
    for doc in documents:
        try:
            snapshot = doc.get('snapshot', {})
            if 'snapshot' not in doc:
                doc['snapshot'] = {}
                
            # Helper to generate and assign embedding
            async def process_field(text_value, target_key, container):
                if text_value and len(text_value) > 10: # Only embed if sufficient text
                    embedding = await llm_service.get_embedding(text_value)
                    if embedding:
                        container[target_key] = embedding

            # 1. Outreach Summary
            await process_field(
                snapshot.get('outreachAISummary'), 
                'outreachAISummary_vector', 
                doc['snapshot']
            )
            
            # 2. Telescreening Summary
            await process_field(
                snapshot.get('teleScreeningAISummary'), 
                'teleScreeningAISummary_vector', 
                doc['snapshot']
            )
            
            # 3. AI Summary Latest Update
            ai_summary = snapshot.get('aiSummary', {})
            if ai_summary:
                if 'aiSummary' not in doc['snapshot']:
                    doc['snapshot']['aiSummary'] = {}
                await process_field(
                    ai_summary.get('latestUpdate'), 
                    'latestUpdate_vector', 
                    doc['snapshot']['aiSummary']
                )
                # Also embed comprehensive summary
                await process_field(
                    ai_summary.get('comprehensive'), 
                    'comprehensive_vector', 
                    doc['snapshot']['aiSummary']
                )
            
            # 4. Process medicalProfile fields for semantic search
            medical_profile = doc.get('medicalProfile', {})
            if medical_profile:
                # Process conditions
                if 'conditions' in medical_profile and isinstance(medical_profile['conditions'], list):
                    for condition in medical_profile['conditions']:
                        if isinstance(condition, dict):
                            if 'name' in condition:
                                await process_field(
                                    condition['name'],
                                    'name_vector',
                                    condition
                                )
                            if 'details' in condition:
                                await process_field(
                                    condition['details'],
                                    'details_vector',
                                    condition
                                )
                
                # Process medications
                if 'medications' in medical_profile and isinstance(medical_profile['medications'], list):
                    for medication in medical_profile['medications']:
                        if isinstance(medication, dict) and 'name' in medication:
                            await process_field(
                                medication['name'],
                                'name_vector',
                                medication
                            )
                
                # Process allergies
                if 'allergies' in medical_profile and isinstance(medical_profile['allergies'], list):
                    for allergy in medical_profile['allergies']:
                        if isinstance(allergy, dict):
                            if 'substance' in allergy:
                                await process_field(
                                    allergy['substance'],
                                    'substance_vector',
                                    allergy
                                )
                            if 'reaction' in allergy:
                                await process_field(
                                    allergy['reaction'],
                                    'reaction_vector',
                                    allergy
                                )
                
                # Process familyHistory
                if 'familyHistory' in medical_profile and isinstance(medical_profile['familyHistory'], list):
                    for history in medical_profile['familyHistory']:
                        if isinstance(history, dict) and 'description' in history:
                            await process_field(
                                history['description'],
                                'description_vector',
                                history
                            )
                
                # Process vaccinations
                if 'vaccinations' in medical_profile and isinstance(medical_profile['vaccinations'], list):
                    for vaccination in medical_profile['vaccinations']:
                        if isinstance(vaccination, dict):
                            if 'name' in vaccination:
                                await process_field(
                                    vaccination['name'],
                                    'name_vector',
                                    vaccination
                                )
                            if 'description' in vaccination:
                                await process_field(
                                    vaccination['description'],
                                    'description_vector',
                                    vaccination
                                )
            
            # Use the Cosmos DB 'id' as the Elasticsearch document ID
            doc_id = doc.get('id')
            
            # Remove system fields
            clean_doc = {k: v for k, v in doc.items() if not k.startswith('_')}
            
            # Index the document
            elastic_service.client.index(index=index_name, id=doc_id, document=clean_doc)
            success_count += 1
            
            if success_count % 5 == 0:
                print(f"Indexed {success_count} documents...")
                
        except Exception as e:
            print(f"Failed to index document {doc.get('id')}: {e}")

    print(f"\n--- Sync Complete ---")
    print(f"Successfully indexed {success_count}/{len(documents)} documents.")

if __name__ == "__main__":
    asyncio.run(sync_data())
