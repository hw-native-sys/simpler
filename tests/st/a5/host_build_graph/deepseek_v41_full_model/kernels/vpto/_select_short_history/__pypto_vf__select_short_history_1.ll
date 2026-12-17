; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

; Function Attrs: nounwind writeonly argmemonly
declare void @llvm.hivm.vscatter.v128u16.v300(<128 x i16>, ptr addrspace(6), <128 x i16>, <256 x i1>) #0

declare void @llvm.hivm.mem.bar.vst.vst()

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__select_short_history_1(ptr addrspace(6) %0, i64 %1, i32 %2) #1 {
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 33536
  br label %5

5:                                                ; preds = %aivscope.latch, %3
  %6 = phi i64 [ %53, %aivscope.latch ], [ 0, %3 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %54

8:                                                ; preds = %5
  %9 = mul i64 %1, 256
  %10 = trunc i64 %9 to i16
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %12 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %10, i32 0)
  %13 = sext i32 %2 to i64
  %14 = icmp slt i64 %13, 128
  %15 = select i1 %14, i64 %13, i64 128
  %16 = sub i64 %13, 128
  %17 = icmp sgt i64 %16, 0
  %18 = select i1 %17, i64 %16, i64 0
  %19 = trunc i64 %15 to i32
  %20 = icmp sgt i32 %19, 0
  %21 = select i1 %20, i32 %19, i32 0
  %22 = icmp ult i32 %21, 128
  %23 = select i1 %22, i32 %21, i32 128
  %24 = trunc i64 %18 to i32
  %25 = icmp sgt i32 %24, 0
  %26 = select i1 %25, i32 %24, i32 0
  %27 = icmp ult i32 %26, 128
  %28 = select i1 %27, i32 %26, i32 128
  %29 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %23)
  %30 = extractvalue { <256 x i1>, i32 } %29, 0
  %31 = extractvalue { <256 x i1>, i32 } %29, 1
  %32 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %28)
  %33 = extractvalue { <256 x i1>, i32 } %32, 0
  %34 = extractvalue { <256 x i1>, i32 } %32, 1
  %35 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %36 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %4, i32 0, i32 0, i32 0)
  %37 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %4, i32 256, i32 0, i32 0)
  %38 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %12, i16 128, <256 x i1> %11)
  %39 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %11, i32 1)
  %40 = bitcast <128 x i16> %12 to <64 x i32>
  %41 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %0, <64 x i32> %40, <256 x i1> %11)
  %42 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %41, <128 x i16> %39, <256 x i1> %30)
  %43 = bitcast <128 x i16> %38 to <64 x i32>
  %44 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %0, <64 x i32> %43, <256 x i1> %11)
  %45 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %44, <128 x i16> %39, <256 x i1> %33)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vscatter.v128u16.v300(<128 x i16> %42, ptr addrspace(6) %0, <128 x i16> %12, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vst.vst()
  %46 = bitcast <128 x i16> %42 to <256 x i8>
  %47 = bitcast <128 x i16> %45 to <256 x i8>
  %48 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %46, <256 x i8> %47)
  %49 = extractvalue { <256 x i8>, <256 x i8> } %48, 0
  %50 = extractvalue { <256 x i8>, <256 x i8> } %48, 1
  call void @llvm.hivm.vscatter.v128u16.v300(<128 x i16> %45, ptr addrspace(6) %0, <128 x i16> %38, <256 x i1> %11)
  %51 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %36, <256 x i8> %50, <256 x i1> %35, i32 0)
  %52 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %37, <256 x i8> %50, <256 x i1> %35, i32 1)
  call void @llvm.hivm.mem.bar.vst.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %51, ptr addrspace(6) %4, i32 0, i32 1, i32 0, <256 x i1> %11)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %52, ptr addrspace(6) %4, i32 256, i32 1, i32 0, <256 x i1> %11)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %8
  %53 = add i64 %6, 1
  br label %5, !llvm.loop !1

54:                                               ; preds = %5
  ret void
}

attributes #0 = { nounwind writeonly argmemonly }
attributes #1 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
