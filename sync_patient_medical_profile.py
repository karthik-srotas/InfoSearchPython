import asyncio
import os
from dotenv import load_dotenv
from app.cosmos_service import cosmos_service
from app.elastic_service import elastic_service

load_dotenv()

from app.llm_service import llm_service

async def sync_patient_medical_profile():
    print("--- Syncing patient-medical-profile to Elasticsearch ---")
    
    # 1. Define Index Mapping
    index_name = "patient-medical-profile"
    
    # Create a dynamic mapping that allows all fields
    # We'll use dynamic mapping for most fields, but define vector fields explicitly
    vector_field_config = {
        "type": "dense_vector",
        "dims": 384,  # Dimensions for all-MiniLM-L6-v2
        "index": True,
        "similarity": "cosine"
    }
    
    mapping = {
        "properties": {
            "overview": {
                "properties": {
                    "name_vector": vector_field_config
                }
            },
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
            "habitsAndBehaviors": {
                "properties": {
                    "activity": {
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    },
                    "diet": {
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    },
                    "sleep": {
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    },
                    "smoking": {
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    },
                    "alcoholUse": {
                        "properties": {
                            "description_vector": vector_field_config
                        }
                    }
                }
            },
            "vaccinations": {
                "type": "nested",
                "properties": {
                    "name_vector": vector_field_config,
                    "description_vector": vector_field_config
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
    print("Fetching data from Cosmos DB (patient-medical-profile)...")
    try:
        query = "SELECT * FROM c"
        documents = cosmos_service.execute_query("patient-medical-profile", query)
        print(f"Found {len(documents)} documents in Cosmos DB.")
    except Exception as e:
        print(f"Error fetching from Cosmos DB: {e}")
        return
    
    # 4. Index into Elasticsearch with Embeddings
    print("Generating embeddings and indexing...")
    success_count = 0
    
    for doc in documents:
        try:
            # Helper to generate and assign embedding for text fields
            async def process_field(text_value, target_key, container):
                if text_value and isinstance(text_value, str) and len(text_value) > 10:
                    embedding = await llm_service.get_embedding(text_value)
                    if embedding:
                        container[target_key] = embedding
            
            # Process overview.name
            if 'overview' in doc and 'name' in doc['overview']:
                await process_field(
                    doc['overview']['name'],
                    'name_vector',
                    doc.setdefault('overview', {})
                )
            
            # Process conditions (array)
            if 'conditions' in doc and isinstance(doc['conditions'], list):
                for condition in doc['conditions']:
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
            
            # Process medications (array)
            if 'medications' in doc and isinstance(doc['medications'], list):
                for medication in doc['medications']:
                    if isinstance(medication, dict) and 'name' in medication:
                        await process_field(
                            medication['name'],
                            'name_vector',
                            medication
                        )
            
            # Process allergies (array)
            if 'allergies' in doc and isinstance(doc['allergies'], list):
                for allergy in doc['allergies']:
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
            
            # Process familyHistory (array)
            if 'familyHistory' in doc and isinstance(doc['familyHistory'], list):
                for history in doc['familyHistory']:
                    if isinstance(history, dict) and 'description' in history:
                        await process_field(
                            history['description'],
                            'description_vector',
                            history
                        )
            
            # Process habitsAndBehaviors
            if 'habitsAndBehaviors' in doc:
                habits = doc['habitsAndBehaviors']
                if isinstance(habits, dict):
                    # Activity
                    if 'activity' in habits and 'description' in habits['activity']:
                        await process_field(
                            habits['activity']['description'],
                            'description_vector',
                            habits.setdefault('activity', {})
                        )
                    # Diet
                    if 'diet' in habits and 'description' in habits['diet']:
                        await process_field(
                            habits['diet']['description'],
                            'description_vector',
                            habits.setdefault('diet', {})
                        )
                    # Sleep
                    if 'sleep' in habits and 'description' in habits['sleep']:
                        await process_field(
                            habits['sleep']['description'],
                            'description_vector',
                            habits.setdefault('sleep', {})
                        )
                    # Smoking
                    if 'smoking' in habits and 'description' in habits['smoking']:
                        await process_field(
                            habits['smoking']['description'],
                            'description_vector',
                            habits.setdefault('smoking', {})
                        )
                    # Alcohol
                    if 'alcoholUse' in habits and 'description' in habits['alcoholUse']:
                        await process_field(
                            habits['alcoholUse']['description'],
                            'description_vector',
                            habits.setdefault('alcoholUse', {})
                        )
            
            # Process vaccinations (array)
            if 'vaccinations' in doc and isinstance(doc['vaccinations'], list):
                for vaccination in doc['vaccinations']:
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
    print(f"Successfully indexed {success_count}/{len(documents)} patient medical profiles")

if __name__ == "__main__":
    asyncio.run(sync_patient_medical_profile())

