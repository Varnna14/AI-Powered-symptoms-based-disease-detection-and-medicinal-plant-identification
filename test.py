import requests

YOUTUBE_API_KEY = 'AIzaSyAFQnC_gcxikcEbb_4HR6Y_yvStz6u11RY'  # Replace with your actual key

def get_youtube_videos(plant_name, max_results=6):
    search_query = f"how to grow {plant_name} plant"
    url = f"https://www.googleapis.com/youtube/v3/search"
    
    params = {
        'part': 'snippet',
        'q': search_query,
        'type': 'video',
        'key': YOUTUBE_API_KEY,
        'maxResults': max_results
    }

    response = requests.get(url, params=params)
    data = response.json()

    videos = []
    if "items" in data:
        for item in data["items"]:
            video_id = item["id"]["videoId"]
            title = item["snippet"]["title"]
            thumbnail = item["snippet"]["thumbnails"]["medium"]["url"]
            videos.append({
                "title": title,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "thumbnail": thumbnail
            })
    return videos
