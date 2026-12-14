# **BLM2011 İstatistik ve Olasılık Hesapları Dersi** 

# **Proje Ödevi** 

**Veri Setleri Üzerinde Hipotez Testlerinin Uygulanması** 

**Proje Teslim Tarihi:** 27 Aralık 2026 23:59 

## **1. Projenin Amacı** 

Bu projenin amacı, ders kapsamında öğrenilen hipotez testlerinin gerçek veri setleri üzerinde uygulanması, araştırma problemlerine uygun istatistiksel testlerin belirlenmesi, test varsayımlarının incelenmesi ve elde edilen sonuçların istatistiksel açıdan yorumlanmasıdır. 

### **Proje, iki kişilik gruplar halinde gerçekleştirilecektir.** 

## **2. Veri Seti Seçimi** 

Uygulanacak hipotez testlerine uygun veri setleri seçilmelidir. Proje kapsamında bir veya birden fazla veri seti kullanılabilir. Aynı veri seti, uygun olması durumunda birden fazla hipotez testi için kullanılabilir. Veri setlerinin en az 100 gözlemden oluşması gerekmektedir. 

Veri setleri Kaggle, UCI Machine Learning Repository, TÜİK ve benzeri açık veri kaynaklarından temin edilebilir. 

Kullanılacak her veri seti için aşağıdaki bilgiler verilmelidir: 

- Veri setinin kaynağı ve erişim bağlantısı 

- Veri setinin içeriği ve özellikleri 

- Gözlem sayısı 

- Analizde kullanılacak değişkenler ve değişken türleri 

- İlgili değişkenlere ait temel betimsel istatistikler 

- Varsa gerçekleştirilen veri ön işleme adımları 

## **3. Veri Seti Bildirimi** 

Kullanılacak her veri seti için aşağıda linki verilen forma detaylar girilmelidir. Her grup farklı veri setleri üzerinde çalışmalıdır. Projenize sonradan veri seti eklemeniz gerekirse, formun yanıt düzenleme seçeneği açık kalacaktır, cevabınıza yeni veri setini ekleyebilirsiniz. 

<u>https://forms.gle/GRYZHic2htPG4fNZA</u> 

**Veri setinizi proje teslim tarihine kadar hangi aşamada seçtiğiniz önemli değildir, önemli olan tek kural kullanılan veri setinin tekrar kullanılmamasıdır.** 

Seçilen veri setlerini form cevapları Excel'inden takip edebilirsiniz: 

<u>https://docs.google.com/spreadsheets/d/1S4Mr93LV43YvOM2ecYLkDBXKhLMOMSaSr4bDzJRvxbk/edit? usp=sharing</u> 

## **4. Betimsel İstatistikler ve Veri Görselleştirme** 

Hipotez testleri uygulanmadan önce, analizde kullanılacak değişkenlerin istatistiksel özellikleri incelenmelidir. 

Nicel değişkenler için aşağıdaki betimsel istatistikler hesaplanmalıdır: 

- Aritmetik ortalama 

- Medyan 

- Varyans 

- Standart sapma 

- Minimum ve maksimum değerler 

- Birinci, ikinci ve üçüncü çeyrekler (Q1, Q2, Q3) 

- Değişkenler arası kovaryans 

- Çeyrekler açıklığı (IQR) 

- Aykırı değerlerin tespiti 

Nicel değişkenler için histogram ve kutu grafiği (boxplot) oluşturulmalıdır. Oluşturulan grafikler üzerinden değişkenlerin dağılım özellikleri, simetrik veya çarpık dağılım göstermeleri ve aykırı değerlerin varlığı yorumlanmalıdır. 

Kategorik değişkenler uygun grafiklerle görselleştirilmelidir. 

## **5. Hipotez Testleri** 

Proje kapsamında aşağıdaki hipotez testlerinin her biri için en az bir araştırma sorusu oluşturulmalı ve ilgili test uygulanmalıdır. 

- Tek örneklem ortalama t-testi (One-Sample T-Test) 

- Tek örneklem oran z-testi (One-Proportion Z-Test) 

- Bağımsız iki örneklem ortalama t-testi (Independent Two-Sample T-Test) 

- Bağımlı iki örneklem ortalama t-testi (Paired-Sample T-Test) 

- İki örneklem oran z-testi (Two-Proportion Z-Test) 

Oluşturulan araştırma sorularında hem tek yönlü hem de çift yönlü hipotez testlerine yer verilmelidir. 

Her hipotez testi için aşağıdaki adımlar gerçekleştirilmelidir: 

1. Araştırma sorusunun oluşturulması. 

2. Sıfır hipotezinin (H₀) ve alternatif hipotezin (H₁) belirlenmesi. 

3. Testin tek yönlü veya çift yönlü olduğunun belirtilmesi. 

4. Uygun hipotez testinin seçilmesi ve seçim gerekçesinin açıklanması. 

5. Hipotez testinin varsayımlarının incelenmesi. 

6. Anlamlılık düzeyinin belirlenmesi. 

7. Test istatistiğinin hesaplanması. 

8. Kritik değerlerin ve ret bölgelerinin belirlenmesi. 

9. p-değerinin hesaplanması. 

10. Kritik değer ve p-değeri yöntemleri kullanılarak istatistiksel kararın verilmesi. 

11. Elde edilen sonuçların araştırma sorusu kapsamında yorumlanması. 

## **6. Hesaplama ve Görselleştirme** 

Programlama dili seçiminde herhangi bir kısıtlama bulunmamaktadır. 

- Test istatistikleri, ders kapsamında öğrenilen matematiksel formüller kodlanarak hesaplanmalıdır. 

- Elde edilen sonuçlar hazır istatistik kütüphaneleri kullanılarak doğrulanmalıdır. 

- Her hipotez testi için ilgili teorik dağılım grafiği oluşturulmalıdır. 

- Grafik üzerinde ret bölgeleri, hesaplanan test istatistiği ve p-değerine karşılık gelen alan gösterilmelidir. 

## **7. Karşılaştırmalı Analiz ve Sonuçların Yorumlanması** 

Her hipotez testi için 0,01, 0,05 ve 0,10 anlamlılık düzeylerinde istatistiksel kararlar belirlenmeli ve karşılaştırılmalıdır. Anlamlılık düzeyindeki değişimin hipotez testi sonuçları üzerindeki etkisi açıklanmalıdır. 

Yalnızca sayısal sonuçların sunulması yeterli değildir. Elde edilen sonuçlar araştırma problemi kapsamında yorumlanmalıdır. 

## **8. Proje Arayüzü** 

Programlama dilinden bağımsız bir proje olacağı için kontrolünün yapılabilmesini kolaylaştırmak açısından basit bir arayüz hazırlamanız beklenmektedir. Görselleştirmeler ve analizler arayüz üzerinden test edilecektir. Arayüz kullanımı için bir Readme hazırlamanız faydalı olacaktır. 

## **9. Proje Raporu** 

Proje raporu aşağıdaki bölümleri içermelidir: 

- Kapak sayfası (öğrenci adları, soyadları ve numaraları) 

- Kullanılan veri setlerinin tanıtılması 

- Araştırma soruları ve hipotezler 

- Kullanılan istatistiksel yöntemler 

- Hesaplamalar ve görselleştirmeler 

- Bulgular ve sonuçların yorumlanması 

- Kaynakça 

- Grup üyelerinin projeye katkıları 

## **10. Proje Videosu** 

- Grup üyeleri kameralarını açarak başlangıçta kendilerini tanıtmalıdır. 

- Kullanılan veri setlerinin tanıtılması 

- Araştırma soruları ve oluşturulan hipotezler 

- Hipotez testlerinin seçim gerekçeleri 

- Arayüzün çalıştırılması 

- Grafiklerin ve istatistiksel sonuçların açıklanması 

- Elde edilen bulguların yorumlanması 

- En fazla 10 dakikalık video 

## **11. Proje Teslimi** 

Proje teslimi online yildiz üzerinden gerçekleştirilecektir. Grup üyelerinden birinin proje teslimini yapması yeterlidir. 

Her grup aşağıdaki dosyaları teslim etmelidir: 

- Proje raporu (PDF formatında) 

- Proje videosu 

- Kaynak kod dosyaları 

- Kullanılan veri setlerinin erişim bağlantıları 

## **12. Dikkat Edilmesi Gerekenler** 

- Veri setinizi belirlemeden önce yukarıdaki bağlantı üzerinden ilgili veri setinin başka bir grup tarafından alınıp alınmadığını kontrol ediniz. Aynı veri setinin birden fazla grup tarafından kullanılması durumunda forma ilk giren grubun seçimi geçerli sayılacak, diğer gruplara **%50 puan kesintisi** uygulanacaktır. Listeyi kontrol etmemek veya veri setini forma girmeyi unutmak mazeret olarak sayılmayacaktır. 

- Hazır istatistiksel fonksiyonlar ile matematiksel formüllerin kodlanması sonucunda elde edilen değerler farklılık gösterebilir. Bu durumda kullanılan fonksiyonların varsayılan parametreleri kontrol edilmeli ve ders kapsamında öğrenilen yöntemlere uygun şekilde düzenlenmelidir. Parametreler doğru şekilde ayarlanmasına rağmen yuvarlama işlemlerinden veya sayısal hesaplama hassasiyetinden kaynaklanan farklılıklar oluşabilir, bunda problem yoktur. 

- Normal dağılım varsayımının değerlendirilmesinde örneklem büyüklüğü, dağılımın çarpıklığı, aykırı değerler ve Merkezi Limit Teoremi dikkate alınmalıdır. Yeterince büyük örneklemlerde, Merkezi Limit Teoremi kapsamında örneklem ortalamasının dağılımı yaklaşık normal kabul edilerek ilgili hipotez testleri uygulanabilir.  Gerekli durumlarda uygun veri dönüşüm yöntemleri uygulanabilir. 

