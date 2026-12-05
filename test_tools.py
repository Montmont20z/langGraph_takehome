from src.tools import web_search, retrieve_document

# Test 1: Web search
# web_results = web_search.invoke({
#     "query": "GPU memory fragmentation management"
# })

# print("=== WEB SEARCH ===")
# print(web_results)


# Test 2: Local document retrieval
document_results = retrieve_document.invoke({
    "query": "What is the Authentication method"
})

print("\n=== DOCUMENT RETRIEVAL ===")
print(document_results)
