// data/graph/company_org.txt 를 손으로 옮긴 그래프. MERGE라 여러 번 실행해도 중복되지 않는다.
MERGE (kim:Person {name:'김도윤'}) SET kim.title='대표이사', kim.founded_year=2019
MERGE (lee:Person {name:'이준호'}) SET lee.title='기술본부장'
MERGE (park:Person {name:'박서연'}) SET park.title='플랫폼팀장'
MERGE (choi:Person {name:'최민재'}) SET choi.title='보안팀장'
MERGE (jung:Person {name:'정하은'}) SET jung.title='백엔드 개발자'
MERGE (yoon:Person {name:'윤지호'})
MERGE (han:Person {name:'한예린'}) SET han.title='인프라팀장'
MERGE (tech:Division {name:'기술본부'})
MERGE (plat:Team {name:'플랫폼팀'})
MERGE (sec:Team {name:'보안팀'})
MERGE (infra:Team {name:'인프라팀'})
MERGE (db:Product {name:'한빛DB'}) SET db.launched=2024
MERGE (gpu:Project {name:'GPU 인스턴스 프로젝트'}) SET gpu.target='2026 Q4'
MERGE (seoul:Region {name:'서울 리전'})
MERGE (busan:Region {name:'부산 리전'})
MERGE (inc:Incident {name:'서울 리전 네트워크 장애'}) SET inc.date='2026-08'
MERGE (doc:Document {name:'정보보안 핸드북'})
MERGE (lee)-[:REPORTS_TO]->(kim)
MERGE (park)-[:REPORTS_TO]->(lee)
MERGE (choi)-[:REPORTS_TO]->(lee)
MERGE (han)-[:REPORTS_TO]->(lee)
MERGE (jung)-[:REPORTS_TO]->(park)
MERGE (lee)-[:LEADS]->(tech)
MERGE (park)-[:LEADS]->(plat)
MERGE (choi)-[:LEADS]->(sec)
MERGE (han)-[:LEADS]->(infra)
MERGE (park)-[:LEADS]->(gpu)
MERGE (plat)-[:PART_OF]->(tech)
MERGE (sec)-[:PART_OF]->(tech)
MERGE (infra)-[:PART_OF]->(tech)
MERGE (park)-[:MEMBER_OF]->(plat)
MERGE (jung)-[:MEMBER_OF]->(plat)
MERGE (choi)-[:MEMBER_OF]->(sec)
MERGE (yoon)-[:MEMBER_OF]->(infra)
MERGE (han)-[:MEMBER_OF]->(infra)
MERGE (plat)-[:DEVELOPS]->(db)
MERGE (jung)-[:WORKS_ON {role:'백업 기능'}]->(db)
MERGE (jung)-[:WORKS_ON]->(gpu)
MERGE (yoon)-[:WORKS_ON]->(gpu)
MERGE (sec)-[:REVIEWED {what:'접근 제어 설계'}]->(db)
MERGE (choi)-[:WROTE]->(doc)
MERGE (infra)-[:OPERATES]->(seoul)
MERGE (infra)-[:OPERATES]->(busan)
MERGE (inc)-[:OCCURRED_IN]->(seoul)
MERGE (infra)-[:RESPONDED_TO]->(inc)
MERGE (sec)-[:RESPONDED_TO {what:'원인 분석 보고서'}]->(inc);
