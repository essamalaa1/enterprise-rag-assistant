import sys

def run_ingestion():
    print("\n" + "-"*40)
    print("🚀 STARTING INGESTION PROCESS...")
    print("-"*40)
    
    import ingest 
    
    documents = ingest.fetch_documents()
    chunks = ingest.create_chunks(documents)
    ingest.create_embeddings(chunks)
    print("\n✅ Ingestion complete! Your database is up to date.")

def run_chat():
    print("\n" + "-"*40)
    print("🧠 LOADING LLM AND VECTOR DB...")
    print("Please wait. This may take 1-3 minutes depending on your hardware.")
    print("-"*40)
    
    # Imported here to prevent loading the 3B model unless we actually want to chat
    import answer 
    
    print("\n" + "="*50)
    print("💬 Welcome to the Insurellm Assistant!")
    print("Type 'quit' or 'exit' to stop.")
    print("="*50)
    
    history = []

    while True:
        try:
            user_input = input("\nYou: ")
            
            if user_input.lower() in ['quit', 'exit']:
                print("Ending session. Goodbye!")
                break
                
            if not user_input.strip():
                continue

            response, docs = answer.answer_question(user_input, history)

            print(f"\nAssistant: {response}")

            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})

        except KeyboardInterrupt:
            print("\nForce quitting. Goodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")

def main():
    while True:
        print("\n" + "="*40)
        print("🏢 Insurellm RAG Control Panel")
        print("="*40)
        print("1. Update Knowledge Base (Run Ingest)")
        print("2. Start Chat Interface (Run Answer)")
        print("3. Do Both (Ingest, then Chat)")
        print("4. Exit program")
        
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == '1':
            run_ingestion()
        elif choice == '2':
            run_chat()
            break # Exit the menu loop after chat ends
        elif choice == '3':
            run_ingestion()
            run_chat()
            break
        elif choice == '4':
            print("Goodbye!")
            sys.exit(0)
        else:
            print("❌ Invalid choice. Please type 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()