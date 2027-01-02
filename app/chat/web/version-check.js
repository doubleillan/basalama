'use strict';
(()=>{
  const panel=document.querySelector('.github-version');
  if(!panel)return;
  const label=panel.querySelector('[data-version-label]'),detail=panel.querySelector('[data-version-detail]');
  const button=panel.querySelector('[data-version-refresh]');
  let timer;
  async function load(refresh=false){
    clearTimeout(timer);
    button.disabled=true;
    try{
      const response=await fetch('/api/github-version'+(refresh?'?refresh=1':''),{
        cache:'no-store',headers:{'X-App-Version-Check':'1','X-Character-Chat':'1'}
      });
      if(!response.ok)throw Error('version');
      const data=await response.json();
      label.textContent=data.label;
      panel.dataset.state=data.status;
      const ids=[data.repository,'설치 '+(data.local?.slice(0,10)||'—')+' · main '+(data.remote?.slice(0,10)||'—')];
      if(data.detail)ids.push(data.detail);
      if(data.checked)ids.push('확인 '+new Date(data.checked*1000).toLocaleTimeString('ko-KR')+' · 30초간 결과 유지');
      detail.textContent=ids.join('\n');
      if(data.status==='checking')timer=setTimeout(()=>load(),1000);
    }catch{
      label.textContent='버전 확인 불가';
      detail.textContent='앱 서버 연결을 확인하세요.';
    }finally{button.disabled=false;}
  }
  button.onclick=()=>load(true);
  load();
})();
