def router(question):

    question = question.strip()

    
    if len(question.split()) < 3:
        return "CLARIFY"

    
    return "RETRIEVE"

def verifier(results):

    
    if not results:
        return False

    
    total_text = ""

    for doc in results:
        total_text += doc.page_content

    
    if len(total_text.strip()) < 100:
        return False

    return True