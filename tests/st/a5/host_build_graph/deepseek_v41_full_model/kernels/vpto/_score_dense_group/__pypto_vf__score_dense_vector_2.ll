; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_dense_vector_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 16640
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %61, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %62

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = sdiv i64 %1, 512
  %10 = mul i64 %9, 512
  %11 = icmp ne i64 %1, %10
  %12 = icmp slt i64 %1, 0
  %13 = icmp ne i1 %12, false
  %14 = and i1 %11, %13
  %15 = add i64 %9, -1
  %16 = select i1 %14, i64 %15, i64 %9
  %17 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  %18 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %8, i32 1)
  br label %19

19:                                               ; preds = %26, %7
  %20 = phi i64 [ %57, %26 ], [ 0, %7 ]
  %21 = phi <128 x i16> [ %53, %26 ], [ %18, %7 ]
  %22 = phi <128 x i16> [ %54, %26 ], [ %18, %7 ]
  %23 = phi <128 x i16> [ %55, %26 ], [ %18, %7 ]
  %24 = phi <128 x i16> [ %56, %26 ], [ %18, %7 ]
  %25 = icmp slt i64 %20, %16
  br i1 %25, label %26, label %58

26:                                               ; preds = %19
  %27 = mul i64 %20, 512
  %28 = add i64 %27, 128
  %29 = add i64 %27, 256
  %30 = add i64 %27, 384
  %31 = mul i64 %27, 2
  %32 = getelementptr i8, ptr addrspace(6) %0, i64 %31
  %33 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %32, i32 0, i32 0, i32 0)
  %34 = mul i64 %28, 2
  %35 = getelementptr i8, ptr addrspace(6) %0, i64 %34
  %36 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %35, i32 0, i32 0, i32 0)
  %37 = mul i64 %29, 2
  %38 = getelementptr i8, ptr addrspace(6) %0, i64 %37
  %39 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %38, i32 0, i32 0, i32 0)
  %40 = mul i64 %30, 2
  %41 = getelementptr i8, ptr addrspace(6) %0, i64 %40
  %42 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %41, i32 0, i32 0, i32 0)
  %43 = bitcast <128 x i16> %33 to <256 x i8>
  %44 = bitcast <128 x i16> %36 to <256 x i8>
  %45 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %43, <256 x i8> %44)
  %46 = extractvalue { <256 x i8>, <256 x i8> } %45, 0
  %47 = extractvalue { <256 x i8>, <256 x i8> } %45, 1
  %48 = bitcast <128 x i16> %39 to <256 x i8>
  %49 = bitcast <128 x i16> %42 to <256 x i8>
  %50 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %48, <256 x i8> %49)
  %51 = extractvalue { <256 x i8>, <256 x i8> } %50, 0
  %52 = extractvalue { <256 x i8>, <256 x i8> } %50, 1
  %53 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %21, <256 x i8> %47, <256 x i1> %17, i32 0)
  %54 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %22, <256 x i8> %47, <256 x i1> %17, i32 1)
  %55 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %23, <256 x i8> %52, <256 x i1> %17, i32 0)
  %56 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %24, <256 x i8> %52, <256 x i1> %17, i32 1)
  %57 = add i64 %20, 1
  br label %19

58:                                               ; preds = %19
  %59 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %21, <128 x i16> %23, <256 x i1> %8)
  %60 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %22, <128 x i16> %24, <256 x i1> %8)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %59, ptr addrspace(6) %3, i32 0, i32 1, i32 0, <256 x i1> %8)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %60, ptr addrspace(6) %3, i32 256, i32 1, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %58
  %61 = add i64 %5, 1
  br label %4, !llvm.loop !1

62:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
