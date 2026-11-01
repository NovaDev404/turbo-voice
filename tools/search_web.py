from ddgs import DDGS
from bs4 import BeautifulSoup
import requests

def search_web(query, num_results=5, extract_content=False):
    """
    Search the web using DuckDuckGo and optionally extract webpage content.
    
    Args:
        query: Search query string
        num_results: Number of search results to return (default: 5)
        extract_content: Whether to extract full text content from the URLs (default: False)
    
    Returns:
        Dictionary with search results and optionally extracted content
    """
    try:
        ddgs = DDGS()
        results = []
        
        # Search using duckduckgo_search librarycd
        search_results = list(ddgs.text(query, max_results=num_results, backend="google", safesearch="moderate"))
        
        for result in search_results:
            results.append({
                "title": result.get("title", ""),
                "url": result.get("href", ""),
                "snippet": result.get("body", "")
            })
        
        # Extract full content if requested
        if extract_content:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            }
            
            for result in results[:3]:  # Limit content extraction to first 3 results
                if result["url"]:
                    try:
                        content_response = requests.get(result["url"], headers=headers, timeout=10)
                        content_response.raise_for_status()
                        content_soup = BeautifulSoup(content_response.text, 'html.parser')
                        
                        # Remove script and style elements
                        for script in content_soup(["script", "style"]):
                            script.decompose()
                        
                        # Get text content
                        text = content_soup.get_text(separator=' ', strip=True)
                        text = ' '.join(text.split())
                        
                        result["content"] = text[:5000] if len(text) > 5000 else text
                    except Exception as e:
                        result["content"] = f"Could not extract content: {str(e)}"
        
        return {
            "query": query,
            "results": results[:num_results],
            "count": len(results[:num_results])
        }
        
    except Exception as e:
        return {
            "query": query,
            "results": [],
            "count": 0,
            "error": str(e)
        }

tool = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the web for information and optionally extract full webpage content. Returns search results with titles, URLs, and snippets. The AI can then use these results to answer questions or provide summaries.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query to search for on the web"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of search results to return (default: 5, max: 10)",
                    "default": 5
                },
                "extract_content": {
                    "type": "boolean",
                    "description": "Whether to extract full text content from the result URLs (default: False)",
                    "default": False
                }
            },
            "required": ["query"]
        },
        "implementation": search_web
    },
    "critical": False
}
