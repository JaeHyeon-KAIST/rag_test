import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import time

def get_professor_details():
    """
    KAIST 기계공학과 교수진 페이지(1, 2페이지)에서 모든 교수의 상세 정보를 스크래핑하는 함수.
    """
    # --- 수정된 부분: 스크래핑할 페이지 목록 ---
    list_pages_to_scrape = [
        "https://me.kaist.ac.kr/team/team_010100.html",
        "https://me.kaist.ac.kr/team/team_010100.html?page=2&plist=&find_field=&find_word=&find_state=&find_ordby=&conf=&mode=1"
    ]
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    # 1. 모든 교수 목록 페이지에서 상세 정보 링크 수집
    all_detail_links = set()
    print("--- 교수 목록 페이지 스캔 시작 ---")
    for page_url in list_pages_to_scrape:
        print(f"페이지 스캔 중: {page_url.split('?')[0]} (페이지 {list_pages_to_scrape.index(page_url) + 1})")
        try:
            response = requests.get(page_url, headers=headers)
            response.raise_for_status()
            response.encoding = 'utf-8'
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            found_on_page = 0
            for item in soup.select('li.item'):
                link_tag = item.find('a', href=True)
                if link_tag and 'team.html?uid=' in link_tag['href']:
                    full_url = urljoin(page_url, link_tag['href'])
                    if full_url not in all_detail_links:
                        all_detail_links.add(full_url)
                        found_on_page += 1
            print(f" -> 해당 페이지에서 {found_on_page}개의 새로운 링크를 찾았습니다.")
                    
        except requests.exceptions.RequestException as e:
            print(f"❌ 오류: 목록 페이지({page_url}) 접속 실패. 다음 페이지로 넘어갑니다. 에러: {e}")
            continue

    print(f"\n--- 스캔 완료: 총 {len(all_detail_links)}명의 고유한 교수 정보 링크를 찾았습니다. ---\n")
    if not all_detail_links:
        return []

    # 2. 각 상세 정보 페이지를 돌면서 정보 추출
    professors_data = []
    detail_headers = headers.copy()
    detail_headers['Referer'] = "https://me.kaist.ac.kr/team/team_010100.html"

    for i, link in enumerate(sorted(list(all_detail_links))):
        try:
            detail_response = requests.get(link, headers=detail_headers)
            detail_response.raise_for_status()
            detail_response.encoding = 'utf-8'
            
            detail_soup = BeautifulSoup(detail_response.text, 'html.parser')
            
            info_box = detail_soup.find('div', class_='txt_bx')
            if not info_box:
                print(f"⚠️ 경고: {link} 페이지에서 정보 박스(div.txt_bx)를 찾지 못했습니다.")
                continue

            name_tag = info_box.find('p', class_='name')
            if not name_tag:
                continue
            
            name = name_tag.get_text(strip=True)
            print(f"({i+1}/{len(all_detail_links)}) {name} 교수님 정보 추출 중...")
            
            details = {"교수": name}
            details_container = info_box.find('div', class_='txt')
            if details_container:
                for dl in details_container.find_all('dl'):
                    dt = dl.find('dt')
                    dd = dl.find('dd')
                    if dt and dd:
                        key = dt.get_text(strip=True).replace(':', '').strip()
                        value = dd.get_text(separator=' ', strip=True)
                        details[key] = value
            
            professors_data.append(details)
            time.sleep(0.1)
            
        except requests.exceptions.RequestException as e:
            print(f"❌ 오류: 상세 페이지({link}) 접속 실패. 에러: {e}")
            continue
            
    return professors_data

# 메인 실행 부분 (기존과 동일)
if __name__ == '__main__':
    all_professors = get_professor_details()
    
    if all_professors:
        print(f"\n✅ 총 {len(all_professors)}명의 교수 정보를 성공적으로 가져왔습니다.\n")
        
        print("---------- 첫 번째 교수 정보 ----------")
        first_prof = all_professors[0]
        for key, value in first_prof.items():
            print(f"✔️ {key}: {value}")
        
        print("\n-------------------------------------\n")

        print("---------- 마지막 교수 정보 ----------")
        last_prof = all_professors[-1]
        for key, value in last_prof.items():
            print(f"✔️ {key}: {value}")
        
        print("\n-------------------------------------")

    else:
        print("\n❌ 최종적으로 교수 정보를 가져오는 데 실패했습니다.")