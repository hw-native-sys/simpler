; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x half> @llvm.hivm.vdups.z.v128f16(half, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half>, <128 x half>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half>, <128 x half>, <256 x i1>)

declare { <256 x i8>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v256i8(ptr addrspace(6), i32, i32, i32)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vsstb.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__sparse_swa_vector_2(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 35408
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %96, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %97

7:                                                ; preds = %4
  %8 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %11 = call <256 x i1> @llvm.hivm.pset.b16(i32 7)
  %12 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 96)
  %13 = extractvalue { <256 x i1>, i32 } %12, 0
  %14 = extractvalue { <256 x i1>, i32 } %12, 1
  %15 = getelementptr i8, ptr addrspace(6) %0, i64 0
  %16 = getelementptr i16, ptr addrspace(6) %0, i64 256
  %17 = getelementptr i16, ptr addrspace(6) %0, i64 257
  %18 = getelementptr i16, ptr addrspace(6) %0, i64 258
  %19 = getelementptr i16, ptr addrspace(6) %0, i64 259
  %20 = mul i64 %1, 16
  %21 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %8, i16 15360, <256 x i1> %9)
  %22 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %8, i16 5, <256 x i1> %9)
  %23 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %8, i16 6, <256 x i1> %9)
  %24 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C04, <256 x i1> %9, i32 1)
  %25 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C01, <256 x i1> %9, i32 1)
  %26 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %8, i16 4, <256 x i1> %9)
  %27 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 15104, <256 x i1> %9, i32 1)
  %28 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C00, <256 x i1> %9, i32 1)
  %29 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %9, i32 1)
  %30 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C08, <256 x i1> %9, i32 1)
  %31 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %11, <256 x i1> %9)
  %32 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C7F, <256 x i1> %9, i32 1)
  %33 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32704, <256 x i1> %9, i32 1)
  %34 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %9, i32 1)
  %35 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 128, <256 x i1> %9, i32 1)
  %36 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %10, <256 x i1> %9)
  %37 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %10, <256 x i1> %31, <256 x i1> %9)
  %38 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %22, i16 15232, <256 x i1> %9)
  %39 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %23, i16 15104, <256 x i1> %9)
  %40 = bitcast <128 x i16> %21 to <128 x half>
  %41 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %13, <256 x i1> %36, <256 x i1> %9)
  %42 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %13, <256 x i1> %9)
  %43 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %26, i16 15360, <256 x i1> %9)
  %44 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half> %40, <128 x half> %24, <256 x i1> %9)
  %45 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %39, <128 x i16> %38, <256 x i1> %44)
  %46 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %40, <128 x half> %25, <256 x i1> %9)
  %47 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %27, <128 x i16> %45, <256 x i1> %46)
  %48 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %40, <128 x half> %28, <256 x i1> %9)
  %49 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %29, <128 x i16> %47, <256 x i1> %48)
  %50 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half> %40, <128 x half> %30, <256 x i1> %9)
  %51 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %49, <128 x i16> %43, <256 x i1> %50)
  %52 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %40, <128 x half> %32, <256 x i1> %9)
  %53 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %33, <128 x i16> %51, <256 x i1> %52)
  br label %54

54:                                               ; preds = %62, %7
  %55 = phi i16 [ %94, %62 ], [ 0, %7 ]
  %56 = phi ptr addrspace(6) [ %65, %62 ], [ %15, %7 ]
  %57 = phi ptr addrspace(6) [ %68, %62 ], [ %16, %7 ]
  %58 = phi ptr addrspace(6) [ %71, %62 ], [ %17, %7 ]
  %59 = phi ptr addrspace(6) [ %74, %62 ], [ %18, %7 ]
  %60 = phi ptr addrspace(6) [ %77, %62 ], [ %19, %7 ]
  %61 = icmp slt i16 %55, 4
  br i1 %61, label %62, label %95

62:                                               ; preds = %54
  %63 = call { <256 x i8>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v256i8(ptr addrspace(6) %56, i32 128, i32 13, i32 1)
  %64 = extractvalue { <256 x i8>, ptr addrspace(6) } %63, 0
  %65 = extractvalue { <256 x i8>, ptr addrspace(6) } %63, 1
  %66 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %57, i32 8, i32 2, i32 1)
  %67 = extractvalue { <128 x i16>, ptr addrspace(6) } %66, 0
  %68 = extractvalue { <128 x i16>, ptr addrspace(6) } %66, 1
  %69 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %58, i32 8, i32 2, i32 1)
  %70 = extractvalue { <128 x i16>, ptr addrspace(6) } %69, 0
  %71 = extractvalue { <128 x i16>, ptr addrspace(6) } %69, 1
  %72 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %59, i32 8, i32 2, i32 1)
  %73 = extractvalue { <128 x i16>, ptr addrspace(6) } %72, 0
  %74 = extractvalue { <128 x i16>, ptr addrspace(6) } %72, 1
  %75 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %60, i32 8, i32 2, i32 1)
  %76 = extractvalue { <128 x i16>, ptr addrspace(6) } %75, 0
  %77 = extractvalue { <128 x i16>, ptr addrspace(6) } %75, 1
  %78 = sext i16 %55 to i64
  %79 = mul i64 %78, 8192
  %80 = add i64 %20, %79
  %81 = getelementptr bfloat, ptr addrspace(6) %3, i64 %80
  %82 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %70, <128 x i16> %67, <256 x i1> %37)
  %83 = bitcast <256 x i8> %64 to <128 x i16>
  %84 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %83, <128 x i16> %34, <256 x i1> %9)
  %85 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %83, <128 x i16> %35, <256 x i1> %9)
  %86 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %73, <128 x i16> %82, <256 x i1> %41)
  %87 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %85, i16 8, <256 x i1> %9)
  %88 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %53, <128 x i16> %84)
  %89 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %88, <128 x i16> %87, <256 x i1> %9)
  %90 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %76, <128 x i16> %86, <256 x i1> %42)
  %91 = bitcast <128 x i16> %89 to <128 x bfloat>
  %92 = bitcast <128 x i16> %90 to <128 x bfloat>
  %93 = call <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat> %91, <128 x bfloat> %92, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vsstb.v128bf16(<128 x bfloat> %93, ptr addrspace(6) %81, i32 4194304, i32 0, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %94 = add i16 %55, 1
  br label %54

95:                                               ; preds = %54
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %95
  %96 = add i64 %5, 1
  br label %4, !llvm.loop !1

97:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
