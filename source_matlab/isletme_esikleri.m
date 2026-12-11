function bant=isletme_esikleri(v,p)
% Ağırlıklı izotonik regresyon, ardından doğrusal eşik enterpolasyonu.
bant=repmat([5,11],3,1); seviye=[0.10,0.90;0.05,0.95;0.20,0.80];
v=v(:); p=p(:); m=isfinite(v)&isfinite(p)&v>=0&v<25;
if ~any(m), return; end
id=floor(2*v(m))+1;
n=accumarray(id,1,[50,1]); med=accumarray(id,p(m),[50,1],@median,NaN);
i=find(n>=10); x=(i-0.5)/2; w=n(i); y=med(i); K=numel(i);
if K<2, return; end
sol=zeros(K,1); sag=sol; agir=sol; duzey=sol; b=0;
for j=1:K
    b=b+1; sol(b)=j; sag(b)=j; agir(b)=w(j); duzey(b)=y(j);
    while b>1 && duzey(b-1)>duzey(b)
        yeni=agir(b-1)+agir(b);
        duzey(b-1)=(agir(b-1)*duzey(b-1)+agir(b)*duzey(b))/yeni;
        agir(b-1)=yeni; sag(b-1)=sag(b); b=b-1;
    end
end
for j=1:b, y(sol(j):sag(j))=duzey(j); end
for s=1:3
    a=[NaN,NaN];
    for k=1:2
        q=seviye(s,k); j=find(y>=q,1);
        if ~isempty(j) && j>1
            a(k)=x(j-1)+(q-y(j-1))*(x(j)-x(j-1))/(y(j)-y(j-1));
        end
    end
    if all(isfinite(a)) && a(1)<a(2), bant(s,:)=a; end
end
end
